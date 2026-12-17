// Replay stored expressions, never labels, through the browser's production SIMD path.
const fs = require("node:fs"),
  path = require("node:path"),
  assert = require("node:assert/strict");
process.chdir(path.resolve(__dirname, ".."));
require("../website/runtime/engine.js");
(async () => {
  const baseline = process.memoryUsage().rss;
  const m = await CalcEngine.load(Uint8Array.from(fs.readFileSync('model/model.safetensors')).buffer, fs
    .readFileSync('website/runtime/kernel.wasm'));
  assert.equal(m.backend, 'WASM SIMD');
  const loaded = process.memoryUsage().rss;
  let hits = 0,
    n = 0,
    outside = 0,
    diffs = [],
    ms = 0,
    tokens = 0;
  const file = fs.readFileSync('benchmark/results/predictions.jsonl', 'utf8');
  for (const row of file.trim().split('\n')) {
    const {
      question,
      mode,
      expected,
      raw,
      eos,
      group
    } = JSON.parse(row);
    const p = await m.run(question, mode, () => {});
    n++;
    ms += p.ms;
    tokens += p.count;
    if (raw !== p.raw || p.ended !== eos) diffs.push({
      question,
      mode,
      ref: raw,
      wasm: p.raw
    });
    if (p.ended && p.raw.split('@').at(-1) === expected && (mode === 'instant' || p.raw.includes('@'))) {
      if (group === 'extra') outside++;
      else hits++;
    }
  }
  console.log(JSON.stringify({
    n,
    hits,
    outside,
    ms,
    tokens,
    baseline,
    loaded,
    peakKiB: process.resourceUsage().maxRSS,
    disagreements: diffs.length,
    examples: diffs.slice(0, 5)
  }, null, 2))
})().catch(e => {
  console.error(e);
  process.exitCode = 1
})
