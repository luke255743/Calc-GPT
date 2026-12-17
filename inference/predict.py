"""Greedy, incremental FP32 reference inference. No label generation here."""

import argparse, hashlib, json
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from train.core import Model, V, BOS, EOS, CTX, H, D, normalize, encode

ROOT = Path(__file__).resolve().parents[1]


def load():
    path = ROOT / "model/model.safetensors"
    cfg = json.loads((ROOT / "model/config.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != cfg["sha256"]:
        raise ValueError("Checksum mismatch")
    model = Model()
    model.load_state_dict(load_file(path))
    return model.eval()


@torch.inference_mode()
def generate(m, questions, mode):
    """Batches are grouped by prompt length. Return raw generations and EOS flags."""
    prompt = [
        [BOS] + encode(normalize(q) + ("!" if mode == "thinking" else "@")) for q in questions
    ]
    if len({len(x) for x in prompt}) != 1:
        raise ValueError("Batch prompts of the same length")
    ids = torch.tensor(prompt)
    n = ids.size(1)
    active = list(range(len(prompt)))
    outputs = [""] * len(active)
    ended = [False] * len(active)
    cache = [None] * len(m.blocks)
    for i in range(min(160 if mode == "thinking" else 16, CTX - n)):
        pos = torch.arange(n) if i == 0 else torch.tensor([n + i - 1])
        x = m.emb(ids) + m.pos(pos)
        for j, b in enumerate(m.blocks):
            batch, t, _ = x.shape
            q, k, v = (
                b.qkv(b.n1(x)).reshape(batch, t, 3, H, D // H).permute(2, 0, 3, 1, 4).unbind(0)
            )
            if i:
                oldk, oldv = cache[j]
                k = torch.cat([oldk, k], dim=2)
                v = torch.cat([oldv, v], dim=2)
            cache[j] = k, v
            a = F.scaled_dot_product_attention(q, k, v, is_causal=(i == 0))
            x = x + b.o(a.transpose(1, 2).reshape(batch, t, D))
            x = x + b.f2(F.gelu(b.f1(b.n2(x))))
        z = m.head(m.norm(x[:, -1])).argmax(-1)
        keep = []
        for l, tok in enumerate(z.tolist()):
            j = active[l]
            if tok == EOS:
                ended[j] = True
            else:
                outputs[j] += V[tok] if tok < len(V) else "?"
                keep.append(l)
        if not keep:
            break
        if len(keep) < len(active):
            idx = torch.tensor(keep)
            active = [active[k] for k in keep]
            cache = [(k.index_select(0, idx), v.index_select(0, idx)) for k, v in cache]
            z = z.index_select(0, idx)
        ids = z[:, None]
    return list(zip(outputs, ended))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("expression")
    p.add_argument("--mode", choices=["instant", "thinking"], default="thinking")
    a = p.parse_args()
    raw, ended = generate(load(), [a.expression], a.mode)[0]
    print(json.dumps(dict(output=raw, eos=ended)))
