"""Static distribution checks. Only the standard library is required."""

from pathlib import Path
import base64, hashlib, json, re, sys, zipfile
from html.parser import HTMLParser
from urllib.parse import urlsplit

public = Path(sys.argv[1])


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if "id" in d:
            assert d["id"] not in self.ids
            self.ids.add(d["id"])
        for k in ("src", "href"):
            if k in d:
                self.links.append(d[k])


html = (public / "index.html").read_text()
page = Links()
page.feed(html)
for url in page.links:
    if url.startswith("#"):
        assert url[1:] in page.ids, url
    elif not urlsplit(url).scheme:
        assert (public / url).is_file(), url
assert "assets/film.mp4" in (public / "app.js").read_text()
assert (public / "assets/film.mp4").stat().st_size > 500000
portable = (public / "portable.js").read_text()
packed = json.loads(portable.split("=", 1)[1].rstrip(";"))
data = base64.b64decode(packed["model"])
assert data == (public / "model.safetensors").read_bytes()
assert (
    hashlib.sha256(data).hexdigest()
    == "0344c1f6d09e9562c4e7b52aa68f8262d4092aeea90cfa13b2df4f15a17ee091"
)
assert base64.b64decode(packed["wasm"]) == (public / "runtime/kernel.wasm").read_bytes()
single = (public / "Calc-GPT-Offline.html").read_text()
assert portable in single and "<script src=" not in single and 'src="assets/' not in single
assert 'href="style.css"' not in single
with zipfile.ZipFile(public / "Calc-GPT-source.zip") as z:
    assert z.testzip() is None
    assert z.read("Calc-GPT/model/model.safetensors") == data
    for path in z.namelist():
        assert not re.search(r"(__pycache__|/\.git/|\.pt$|\.env|/dist/|\.DS_Store|\.zip$)", path)
    assert all(
        "Calc-GPT/" + f in z.namelist()
        for f in [
            "LICENSE",
            "README.md",
            "train/core.py",
            "benchmark/results/predictions.jsonl",
            ".github/workflows/pages.yml",
        ]
    )
print("Pages files, offline bundle, downloads, weights and source archive passed")
