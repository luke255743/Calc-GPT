"""Portable reference driver for the two supplied curriculum samplers.
Only an explicit CLI invocation trains. Public release weights are read-only.
"""

from pathlib import Path
import argparse, json, math, random, time
from contextlib import nullcontext
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from train.core import Model, batch, pool, evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--budget", type=float, default=1e16)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--sampler", choices=("online", "pool"), default="online")
    p.add_argument("--pool-size", type=int, default=65536)
    p.add_argument("--refresh-steps", type=int, default=500)
    p.add_argument("--save-seconds", type=float, default=20)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--eval-count", type=int, default=100)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.batch is None:
        a.batch = 64 if a.sampler == "online" else 1024
    if (
        a.budget <= 0
        or a.max_steps < 0
        or not 1 <= a.eval_count <= 100
        or min(a.batch, a.pool_size, a.refresh_steps) < 1
    ):
        p.error("Invalid training arguments")
    out = a.out.resolve()
    if out.is_relative_to(Path(__file__).resolve().parents[1]):
        p.error("Choose a new output folder outside the source tree")
    out.mkdir(parents=True, exist_ok=True)
    ck = out / "checkpoint.pt"
    if not a.resume and any(out.iterdir()):
        p.error("Use an empty output folder or --resume")
    torch.manual_seed(810)
    r = random.Random(810)
    model = Model().to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0006)
    n = sum(x.numel() for x in model.parameters())
    step = tokens = flops = 0
    if a.resume:
        state = torch.load(ck, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        step, tokens, flops = (state[k] for k in ["step", "tokens", "flops"])
        r.setstate(state["rng"])
        torch.set_rng_state(state["torch_rng"])
    if a.sampler == "pool":
        torch.set_float32_matmul_precision("high")
    runner = torch.compile(model, dynamic=False) if a.compile else model
    start = step
    last = time.monotonic()
    bank = None
    prev = -1

    def save():
        torch.save(
            dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                step=step,
                tokens=tokens,
                flops=flops,
                rng=r.getstate(),
                torch_rng=torch.get_rng_state(),
            ),
            out / "checkpoint.tmp",
        )
        (out / "checkpoint.tmp").replace(ck)

    while flops < a.budget and (not a.max_steps or step - start < a.max_steps):
        u = flops / a.budget
        stage = 0 if u < 0.15 else 1 if u < 0.4 else 2
        if a.sampler == "online":
            x, y = batch(r, stage, a.batch, a.device)
        else:
            if bank is None or stage != prev or step % a.refresh_steps == 0:
                bank = pool(r, stage, a.pool_size, a.device)
                prev = stage
            bx, by = r.choices(bank, weights=[len(z[0]) for z in bank])[0]
            idx = torch.randint(len(bx), (a.batch,), device=a.device)
            x, y = bx[idx], by[idx]
        opt.param_groups[0]["lr"] = (
            0.0006 * min(1, (step + 1) / 100) * (0.1 + 0.9 * (1 + math.cos(math.pi * u)) / 2)
        )
        opt.zero_grad(set_to_none=True)
        with (
            torch.autocast(device_type=torch.device(a.device).type, dtype=torch.bfloat16)
            if a.bf16
            else nullcontext()
        ):
            loss = F.cross_entropy(runner(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        opt.step()
        step += 1
        tokens += x.numel()
        flops += 6 * n * x.numel()
        if step % 100 == 0:
            print(step, flops / a.budget, loss.item(), flush=True)
        if time.monotonic() - last >= a.save_seconds:
            save()
            last = time.monotonic()
    save()
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
        str(out / "model.safetensors"),
    )
    report = dict(
        parameters=n,
        steps=step,
        tokens=tokens,
        estimated_flops=flops,
        budget=a.budget,
        eval=evaluate(model, a.device, a.eval_count),
    )
    (out / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
