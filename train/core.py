"""Calc-GPT Ultimate: reference model, supervised data generation and evaluation."""

import random, re, unicodedata
import torch
from torch import nn
from torch.nn import functional as F

V = "0123456789+-*/=.()%~:;!@"
PAD = len(V)
BOS = PAD + 1
EOS = PAD + 2
VOC = PAD + 3
CTX = 256
D = 192
H = 6
L = 6
FF = 640


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1 = nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D)
        self.o = nn.Linear(D, D)
        self.n2 = nn.LayerNorm(D)
        self.f1 = nn.Linear(D, FF)
        self.f2 = nn.Linear(FF, D)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(b, t, 3, H, D // H).permute(2, 0, 3, 1, 4).unbind(0)
        x = x + self.o(
            F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, d)
        )
        return x + self.f2(F.gelu(self.f1(self.n2(x))))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOC, D)
        self.pos = nn.Embedding(CTX, D)
        self.blocks = nn.ModuleList([Block() for _ in range(L)])
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, VOC)

    def forward(self, x):
        x = self.emb(x) + self.pos(torch.arange(x.shape[1], device=x.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))


def normalize(s):
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"\s+", "", s)
    for a, b in [
        ("dividedby", "/"),
        ("multipliedby", "*"),
        ("plus", "+"),
        ("minus", "-"),
        ("times", "*"),
        ("equals", "="),
        ("加上", "+"),
        ("减去", "-"),
        ("乘以", "*"),
        ("除以", "/"),
        ("等于", "="),
        ("たす", "+"),
        ("ひく", "-"),
        ("かける", "*"),
        ("わる", "/"),
        ("加", "+"),
        ("減", "-"),
        ("减", "-"),
        ("乘", "*"),
        ("除", "/"),
        ("×", "*"),
        ("÷", "/"),
        ("−", "-"),
    ]:
        s = s.replace(a, b)
    s = s.rstrip("=")
    if not s or not re.fullmatch(r"[0-9+*/.()\-]+", s) or len(s) > CTX - 20:
        raise ValueError("Unsupported expression")
    return s + "="


def encode(s):
    return [V.index(c) for c in s]


def split(s):
    import hashlib

    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=4).digest(), "little") % 10 == 0


def sample(r, stage, kind=None):
    k = kind or r.choice(
        ["add", "sub", "mul", "div"] + (["rem", "decimal", "mix", "paren"] if stage >= 2 else [])
    )
    n = [99, 999, 9999][stage]
    a = r.randint(0, n)
    b = r.randint(0, n)
    c = r.randint(1, 9)
    if k == "add":
        return f"{a}+{b}", str(a + b)
    if k == "sub":
        return f"{a}-{b}", str(a - b)
    if k == "mul":
        a = r.randint(0, min(n, 999))
        return f"{a}*{c}", str(a * c)
    if k == "div":
        a = r.randint(0, min(n // c, 999))
        return f"{a * c}/{c}", str(a)
    if k == "rem":
        a = r.randint(0, 999)
        return f"{a}/{c}", f"{a // c}~{a % c}" if a % c else str(a // c)
    if k == "decimal":
        a = r.randint(0, 999)
        b = r.randint(0, 999)
        op = r.choice("+-")
        z = a + b if op == "+" else a - b
        return f"{a / 10:.1f}{op}{b / 10:.1f}", f"{z / 10:.1f}"
    a = r.randint(0, 99)
    b = r.randint(0, 99)
    return (
        (f"({a}+{b})*{c}", str((a + b) * c)) if k == "paren" else (f"{a}+{b}*{c}", str(a + b * c))
    )


def trace(q, a):
    # Only used for constructing supervised training labels, never inference.
    if "(" in q:
        x, y, c = map(int, re.findall(r"\d+", q))
        return f"{x}+{y}={x + y};{x + y}*{c}={a};"
    if "+" in q and "*" in q:
        x, y, c = map(int, re.findall(r"\d+", q))
        return f"{y}*{c}={y * c};{x}+{y * c}={a};"
    x, op, y = re.fullmatch(r"([0-9.]+)([+*/-])([0-9.]+)", q).groups()
    if "." in x or "." in y:
        u = int(x.replace(".", ""))
        v = int(y.replace(".", ""))
        z = u + v if op == "+" else u - v
        return f"{u}{op}{v}={z};{z}/10={a};"
    u, v = int(x), int(y)
    if op == "/":
        rem = 0
        parts = []
        for digit in x:
            n = rem * 10 + int(digit)
            d, rem = divmod(n, v)
            parts.append(f"{n}/{v}={d}~{rem};")
        return "".join(parts)
    if op == "-" and u < v:
        u, v = v, u
    carry = 0
    parts = []
    for i in range(max(len(str(u)), len(str(v))) if op != "*" else len(str(u))):
        d = u // 10**i % 10
        e = v if op == "*" else v // 10**i % 10
        if op == "+":
            z = d + e + carry
            parts.append(f"{d}+{e}+{carry}={z};")
            carry = z // 10
        elif op == "*":
            z = d * e + carry
            parts.append(f"{d}*{e}+{carry}={z};")
            carry = z // 10
        else:
            z = d - e - carry
            parts.append(f"{d}-{e}-{carry}={z};")
            carry = int(z < 0)
    return "".join(parts)


def batch(r, stage, b, device):
    rows = []
    masks = []
    for _ in range(b):
        while True:
            q, a = sample(r, r.randint(0, stage) if r.random() < 0.3 else stage)
            if not split(q):
                break
        thinking = r.random() < 0.8
        p = [BOS] + encode(q + "=" + ("!" if thinking else "@"))
        row = p + encode((trace(q, a) + "@" if thinking else "") + a) + [EOS]
        rows.append(row)
        masks.append(len(p) - 1)
    t = max(map(len, rows))
    assert t <= CTX
    x = torch.full((b, t - 1), PAD, dtype=torch.long)
    y = torch.full_like(x, -100)
    for i, row in enumerate(rows):
        x[i, : len(row) - 1] = torch.tensor(row[:-1])
        y[i, masks[i] : len(row) - 1] = torch.tensor(row[masks[i] + 1 :])
    return x.to(device), y.to(device)


def pool(r, stage, size, device):
    # Fixed-length buckets reduce padding and keep tensor shapes stable.
    buckets = {}
    for _ in range(size):
        while True:
            q, a = sample(r, r.randint(0, stage) if r.random() < 0.3 else stage)
            if not split(q):
                break
        thinking = r.random() < 0.8
        p = [BOS] + encode(q + "=" + ("!" if thinking else "@"))
        row = p + encode((trace(q, a) + "@" if thinking else "") + a) + [EOS]
        t = ((len(row) - 1 + 15) // 16) * 16
        buckets.setdefault(t, []).append((row, len(p) - 1))
    result = []
    for t, rows in buckets.items():
        xs = []
        ys = []
        for row, k in rows:
            xs.append(row[:-1] + [PAD] * (t - len(row) + 1))
            ys.append([-100] * k + row[k + 1 :] + [-100] * (t - len(row) + 1))
        result.append((torch.tensor(xs, device=device), torch.tensor(ys, device=device)))
    return result


@torch.no_grad()
def evaluate(m, device, count=40):
    m.eval()
    r = random.Random(2026)
    out = {}
    for k in ["add", "sub", "mul", "div", "rem", "decimal", "mix", "paren"]:
        qs = {}
        if not 1 <= count <= 100:
            raise ValueError("Use benchmark/run.py for larger evaluations")
        while len(qs) < count:
            q, a = sample(r, 2, k)
            if split(q):
                qs[q] = a
        for mode in ["instant", "thinking"]:
            good = 0
            examples = []
            items = list(qs.items())
            for q, a in items:
                ids = [BOS] + encode(q + "=" + ("!" if mode == "thinking" else "@"))
                result = []
                ended = False
                for _ in range(min(160 if mode == "thinking" else 16, CTX - len(ids))):
                    z = m(torch.tensor([ids], device=device))[0, -1].argmax().item()
                    if z == EOS:
                        ended = True
                        break
                    ids.append(z)
                    result.append(V[z] if z < len(V) else "?")
                raw = "".join(result)
                pred = raw.rsplit("@", 1)[-1]
                good += ended and pred == a and (mode == "instant" or "@" in raw)
                if len(examples) < 3:
                    examples.append([q, a, raw])
            out[k + "_" + mode] = {
                "correct": good,
                "total": count,
                "accuracy": good / count,
                "examples": examples,
            }
    m.train()
    return out
