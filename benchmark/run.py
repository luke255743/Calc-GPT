"""Disjoint, deterministic arithmetic holdout. Ground truth never enters the decoder."""

import json, random, argparse, hashlib, time
from collections import defaultdict
from pathlib import Path
import torch
from train.core import split, sample
from inference.predict import load, generate, ROOT

SEED = 20261217
KINDS = ["add", "sub", "mul", "div", "rem", "decimal", "mix", "paren"]


def original():
    r = random.Random(2026)
    allq = set()
    data = json.loads((ROOT / "benchmark/original.json").read_text())
    for k in KINDS:
        items = {}
        while len(items) < 100:
            q, a = sample(r, 2, k)
            if split(q):
                items[q] = a
        for mode in ["instant", "thinking"]:
            assert list(items.items())[:3] == [
                (q, a) for q, a, _ in data["eval"][k + "_" + mode]["examples"]
            ]
        allq.update(items)
    return allq


def cases(n):
    old = original()
    seen = set(old)
    for i, k in enumerate(KINDS + ["extra"]):
        r = random.Random(SEED + i)
        items = {}

        def take(q, a):
            if q not in seen and split(q) and len(items) < n:
                seen.add(q)
                items[q] = a

        if k in ["rem", "div", "mul"]:
            for b in range(1, 10):
                for a in range(1000):
                    if k == "mul":
                        take(f"{a}*{b}", str(a * b))
                    elif k == "div":
                        take(f"{a * b}/{b}", str(a))
                    elif a % b:
                        take(f"{a}/{b}", f"{a // b}~{a % b}")
        elif k == "extra":
            for j in range(n):
                for _ in range(10000):
                    a, b = r.randint(10000, 99999), r.randint(10000, 99999)
                    m, c = r.randint(100, 999), r.randint(10, 99)
                    x, y = r.randint(0, 99), r.randint(0, 99)
                    q, ans = [
                        (f"{a}+{b}", a + b),
                        (f"{a}-{b}", a - b),
                        (f"{m}*{c}", m * c),
                        (f"({x}+{y})*{c}", (x + y) * c),
                    ][j % 4]
                    take(q, str(ans))
                    if len(items) > j:
                        break
        else:
            for _ in range(200000):
                if len(items) >= n:
                    break
                take(*sample(r, 2, k))
        if k not in ("div", "rem", "mul"):
            assert len(items) == n
        yield k, items


def run(n, out):
    torch.set_num_threads(4)
    m = load()
    out.mkdir(parents=True, exist_ok=True)
    summary = {"seed": SEED, "target_per_kind": n, "original_unique": len(original()), "groups": {}}
    with (out / "predictions.jsonl").open("w") as f:
        for k, items in cases(n):
            bylen = defaultdict(list)
            for q in items:
                bylen[len(q)].append(q)
            summary["groups"][k] = {}
            for mode in ["instant", "thinking"]:
                hits = 0
                start = time.monotonic()
                for length, batch in sorted(bylen.items()):
                    for i in range(0, len(batch), 128):
                        qs = batch[i : i + 128]
                        for q, (s, end) in zip(qs, generate(m, qs, mode)):
                            ok = (
                                end
                                and s.rsplit("@", 1)[-1] == items[q]
                                and (mode == "instant" or "@" in s)
                            )
                            hits += ok
                            f.write(
                                json.dumps(
                                    dict(
                                        group=k,
                                        mode=mode,
                                        question=q,
                                        expected=items[q],
                                        raw=s,
                                        eos=end,
                                        correct=ok,
                                    ),
                                    separators=(",", ":"),
                                )
                                + "\n"
                            )
                summary["groups"][k][mode] = [hits, len(items)]
                print(k, mode, hits, len(items), round(time.monotonic() - start, 2), flush=True)
                f.flush()
    summary["sha256"] = hashlib.sha256((out / "predictions.jsonl").read_bytes()).hexdigest()
    (out / "scores.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "recheck")
    p.add_argument("--count", type=int, choices=range(1, 1001), metavar="1..1000", default=1000)
    a = p.parse_args()
    run(a.count, a.out)
