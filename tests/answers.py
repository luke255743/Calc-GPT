"""Independent label audit. Only used on saved benchmark data."""

import json, re
from pathlib import Path
from decimal import Decimal


def solve(q):
    if "/" in q:
        a, b = map(int, q.split("/"))
        d, r = divmod(a, b)
        return str(d) + (f"~{r}" if r else "")
    if "*" in q and "+" in q:
        a, b, c = map(int, re.findall("[0-9]+", q))
        return str((a + b) * c if q.startswith("(") else a + b * c)
    a, op, b = re.fullmatch(r"([0-9.]+)([+*-])([0-9.]+)", q).groups()
    a, b = Decimal(a), Decimal(b)
    return str({"+": a + b, "-": a - b, "*": a * b}[op])


if __name__ == "__main__":
    file = Path(__file__).resolve().parents[1] / "benchmark/results/predictions.jsonl"
    for i, s in enumerate(file.read_text().splitlines(), 1):
        r = json.loads(s)
        assert r["expected"] == solve(r["question"]), r
    print(i, "labels checked")
