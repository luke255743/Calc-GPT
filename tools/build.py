"""Local, deterministic Pages build. No online service, credentials or external asset host."""

from pathlib import Path
import argparse, base64, json, re, shutil, zipfile, hashlib

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "website"
MODEL = ROOT / "model/model.safetensors"


def enc(p):
    return base64.b64encode(p.read_bytes()).decode("ascii")


def bundle(where):
    # Explicit public inventory. Never include git metadata, local checkpoints or untracked caches.
    with zipfile.ZipFile(where, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for p in sorted(ROOT.rglob("*")):
            rel = p.relative_to(ROOT)
            if not p.is_file() or p.is_symlink():
                continue
            if any(
                s.startswith(".")
                and s not in (".github", ".gitignore", ".nojekyll")
                or s == "__pycache__"
                for s in rel.parts
            ):
                continue
            if len(rel.parts) > 1 and rel.parts[0] not in {
                "train",
                "benchmark",
                "tools",
                "inference",
                "model",
                "website",
                "docs",
                "tests",
                ".github",
                "media",
                "release",
            }:
                continue
            if p.suffix not in [
                ".md",
                ".py",
                ".js",
                ".cjs",
                ".json",
                ".jsonl",
                ".css",
                ".html",
                ".c",
                ".safetensors",
                ".wasm",
                ".ttf",
                ".txt",
                ".jpg",
                ".svg",
                ".webp",
                ".mp4",
                ".cff",
                ".yml",
                ".sh",
            ] and p.name not in ["LICENSE", ".gitignore"]:
                continue
            info = zipfile.ZipInfo("Calc-GPT/" + str(rel.as_posix()), (2026, 12, 17, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            z.writestr(info, p.read_bytes(), compresslevel=5)


def build(out, repo):
    out = out.resolve()
    if out == ROOT or (out.is_relative_to(ROOT) and out != ROOT / "dist"):
        raise ValueError("Use dist or an empty external directory")
    out.mkdir(exist_ok=True, parents=True)
    sha = json.loads((ROOT / "model/config.json").read_text())["sha256"]
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != sha:
        raise ValueError("Model SHA-256 mismatch")
    if repo and not re.fullmatch(r"[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+", repo):
        raise ValueError("Expected OWNER/REPO")

    def copy(p, dest):
        shutil.copyfile(p, out / dest)

    for d in ["assets", "runtime"]:
        shutil.copytree(WEB / d, out / d, dirs_exist_ok=True)
    for f in ["index.html", "style.css", "i18n.js", "app.js"]:
        copy(WEB / f, f)
    for f in ["LICENSE", "NOTICE.md"]:
        copy(ROOT / f, f)
    copy(MODEL, "model.safetensors")
    orig = json.loads((ROOT / "benchmark/original.json").read_text())["eval"]
    groups = {}
    for key, m in orig.items():
        kind, mode = key.split("_")
        groups.setdefault(kind, {})[mode] = [m["correct"], m["total"]]
    scores = json.loads((ROOT / "benchmark/results/scores.json").read_text())
    results = ROOT / "benchmark/results/predictions.jsonl"
    if hashlib.sha256(results.read_bytes()).hexdigest() != scores["sha256"]:
        raise ValueError("Benchmark SHA-256 mismatch")
    copy(results, "predictions.jsonl")
    data = dict(
        orig=groups,
        test=scores["groups"],
        weights=json.loads((WEB / "matrix.json").read_text()),
        repo="https://github.com/" + repo if repo else "",
    )
    datajs = "window.RELEASE=" + json.dumps(data, separators=(",", ":")) + ";"
    (out / "data.js").write_text(datajs)
    inline = dict(
        model=enc(MODEL),
        worker=(WEB / "runtime/engine.js").read_text(),
        wasm=enc(WEB / "runtime/kernel.wasm"),
        license=(ROOT / "LICENSE").read_text(),
    )
    portable = (
        "window.INLINE=" + json.dumps(inline, separators=(",", ":")).replace("</", "<\\/") + ";"
    )
    (out / "portable.js").write_text(portable)
    html = (WEB / "index.html").read_text()
    css = (WEB / "style.css").read_text()
    css = css.replace(
        "assets/SpaceGrotesk.ttf", "data:font/ttf;base64," + enc(WEB / "assets/SpaceGrotesk.ttf")
    )
    html = html.replace('<link rel="stylesheet" href="style.css">', "<style>" + css + "</style>")
    for name, mime in [("calc.svg", "svg+xml")] + [
        ("layer" + str(i) + ".webp", "webp") for i in range(6)
    ]:
        html = html.replace(
            "assets/" + name, "data:image/" + mime + ";base64," + enc(WEB / "assets" / name)
        )
    for name in ["data", "i18n", "app"]:
        script = (
            (datajs + "\n" + portable) if name == "data" else (WEB / (name + ".js")).read_text()
        )
        html = html.replace(
            '<script src="' + name + '.js"></script>', "<script>" + script + "</script>"
        )
    html = html.replace(
        "</body>",
        "<!--\n"
        + (WEB / "assets/spacegrotesk-OFL.txt").read_text().replace("--", "- -")
        + "\n--></body>",
    )
    (out / "Calc-GPT-Offline.html").write_text(html)
    (out / ".nojekyll").touch()
    bundle(out / "Calc-GPT-source.zip")
    print("Built", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "dist")
    p.add_argument("--repo", default="")
    a = p.parse_args()
    build(a.out, a.repo)
