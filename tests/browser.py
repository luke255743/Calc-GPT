import sys, threading, functools, http.server, pathlib, json
from playwright.sync_api import sync_playwright

r = pathlib.Path(__file__).resolve().parents[1]
site = (pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else r / "dist").resolve()
out = r / "recheck"
out.mkdir(exist_ok=True)


class Handler(http.server.SimpleHTTPRequestHandler):
    def copyfile(self, source, outputfile):
        try:
            super().copyfile(source, outputfile)
        except (ConnectionResetError, BrokenPipeError):
            pass

    def log_message(self, *args):
        pass


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(site)))
threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{srv.server_port}/"
examples = json.loads((r / "benchmark/original.json").read_text())["eval"]
qa = []


def bench(p):
    return p.evaluate(
        """async examples=>{
 const e=await Promise.all([fetch('model.safetensors').then(r=>r.arrayBuffer()),fetch('runtime/kernel.wasm').then(r=>r.arrayBuffer())])
 const script=document.createElement('script');script.src='runtime/engine.js';
 await new Promise((resolve,reject)=>{script.onload=resolve;script.onerror=reject;document.head.append(script)});
 let out=[];
 for(const mod of [e[1],null]){
 const engine=await CalcEngine.load(e[0],mod);
 const data=[];let problems=[];
 for(const [kind,area] of Object.entries(examples)){
  for(const [q,_,raw] of area.examples){
   const row=await engine.run(q,kind.split('_')[1],()=>{});
   if(row.raw!==raw||!row.ended)problems.push([q,row.raw,raw]);
   data.push(row)
  }
 }
 const tokens=data.reduce((n,d)=>n+d.count,0),ms=data.reduce((n,d)=>n+d.ms,0);
 out.push({backend:engine.backend, n:data.length,errors:problems,ms:+ms.toFixed(2),tokens,tps:Math.round(tokens*1000/ms)});
 }
 return out;
}""",
        examples,
    )


def ready(p):
    p.wait_for_selector(".status.ready", timeout=13000)


def ask(p, s, mode, expect):
    p.locator("#" + mode).click()
    p.locator("#expr").fill(s)
    p.locator("#run").click()
    p.wait_for_function(
        "!document.querySelector('#expr').disabled && document.querySelector('#raw').textContent.length>0",
        timeout=6000,
    )
    raw = p.locator("#raw").text_content()
    assert raw == expect, (raw, expect)
    return p.locator("#time").inner_text()


with sync_playwright() as pw:
    for engine in [pw.chromium, pw.webkit]:
        browser = engine.launch()
        rec = {"engine": engine.name, "version": browser.version}
        ctx = browser.new_context(viewport={"width": 1440, "height": 950}, reduced_motion="reduce")
        p = ctx.new_page()
        p.set_default_timeout(6000)
        errs = []
        p.on("pageerror", lambda e: errs.append(str(e)))
        p.goto(url)
        ready(p)
        rec["bench"] = bench(p)
        print(rec, flush=True)
        assert not any(b["errors"] for b in rec["bench"])
        assert "SIMD" in p.locator("#state").inner_text()
        for w in [320, 375, 390, 680, 720, 768, 820, 1024, 1440]:
            p.set_viewport_size({"width": w, "height": 880})
            for l in ["en", "ja", "zh"]:
                p.locator("#language").select_option(l)
                if not p.evaluate("document.documentElement.scrollWidth<=innerWidth"):
                    raise AssertionError(
                        "OVERFLOW",
                        w,
                        l,
                        p.evaluate(
                            "[...document.querySelectorAll('*')].filter(e=>e.getBoundingClientRect().right>innerWidth+1).map(e=>[e.tagName,e.className,e.getBoundingClientRect().right]).slice(0,8)"
                        ),
                    )
        p.screenshot(path=out / f"{engine.name}-home.png")
        print("UI", ask(p, "30+27×3", "instant", "101"))
        print("UI", ask(p, "30+27×3", "thinking", "27*3=81;30+81=111;@111"))
        assert p.locator("button#copy").is_enabled()
        p.evaluate("window._clip='';Object.defineProperty(navigator,'clipboard',{value:{writeText:async text=>{window._clip=text}}})")
        p.locator("button#copy").click()
        assert p.evaluate("window._clip")=="27*3=81;30+81=111;@111"
        p.wait_for_timeout(1200)
        p.locator("#lab").screenshot(path=out / f"{engine.name}-lab.png")
        p.locator("#new").click()
        assert "99.34%" in p.locator("#scores").inner_text()
        p.locator("#results").screenshot(path=out / f"{engine.name}-results.png")
        p.locator("#expr").fill("7/0")
        p.locator("#run").click()
        assert "零" in p.locator("#message").inner_text()
        p.locator("#expr").fill("5+@")
        p.locator("#run").click()
        assert "算式" in p.locator("#message").inner_text()
        p.locator("#watch").click()
        p.wait_for_function('document.querySelector("video").currentTime>0.1')
        rec["video"] = p.locator("video").evaluate("v=>[v.readyState,v.currentTime,v.error?.message]")
        assert rec["video"][0] >= 2 and not rec["video"][2]
        p.locator("#close").click()
        assert p.locator("video").evaluate("v=>v.paused")
        for x in ["offline", "weights", "source", "rows"]:
            with p.expect_download() as saved:
                p.locator("#" + x).click()
            assert not saved.value.failure()
        print("links and video", rec["video"], flush=True)
        p.locator("#theme").click()
        p.locator("#language").select_option("ja")
        p.set_viewport_size({"width": 390, "height": 844})
        p.evaluate("window.scrollTo(0,0)")
        p.screenshot(path=out / f"{engine.name}-mobile.png")
        p.locator("#language").select_option("zh")
        p.locator("#theme").click()
        p.locator(".examples button").nth(1).click()
        p.wait_for_function("document.querySelector('#answer').innerText.includes('53')")
        p.goto(url + "?backend=js")
        ready(p)
        assert "JS FP32" in p.locator("#state").inner_text()
        ask(p, "１２乘以３", "thinking", "2*3+0=6;1*3+0=3;@36")
        p.goto((site / "index.html").as_uri())
        ready(p)
        ask(p, "(38+47)×6", "instant", "510")
        ctx.set_offline(True)
        p.goto((site / "Calc-GPT-Offline.html").as_uri())
        ready(p)
        ask(p, "377÷7", "thinking", "3/7=0~3;37/7=5~2;27/7=3~6;@53~6")
        p.evaluate("document.querySelector('#run').click();document.querySelector('#run').click()")
        ready(p)
        assert "停止" in p.locator("#message").inner_text()
        rec["offline"] = ask(p, "30+27×3", "instant", "101")
        assert not errs, errs
        print("PASS", rec, flush=True)
        qa.append(rec)
        (out / "qa.json").write_text(json.dumps(qa, indent=2))
        browser.close()
srv.shutdown()
