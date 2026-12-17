const fs = require('node:fs'),
  assert = require('node:assert/strict'),
  path = require('node:path');
process.chdir(path.resolve(__dirname, '..'));
require('../website/runtime/engine.js');
async function test() {
  const model = Uint8Array.from(fs.readFileSync('model/model.safetensors')).buffer;
  const wasm = fs.readFileSync('website/runtime/kernel.wasm');
  const report = JSON.parse(fs.readFileSync('benchmark/original.json', 'utf8')).eval;
  for (const binary of [wasm, null]) {
    const engine = await globalThis.CalcEngine.load(model, binary);
    assert.equal(engine.backend, binary ? 'WASM SIMD' : 'JS FP32');
    let n = 0,
      ms = 0,
      tokens = 0;
    for (const [key, {
        examples
      }] of Object.entries(report)) {
      for (const [q, _, raw] of examples) {
        let stream = '';
        const a = await engine.run(q, key.split('_')[1], m => {
          assert.equal(m.raw.slice(0, -1), stream);
          stream = m.raw
        });
        assert.equal(a.raw, raw, q);
        assert.equal(a.raw, stream);
        assert.ok(a.ended);
        n++;
        ms += a.ms;
        tokens += a.count;
      }
    }
    console.log(engine.backend, {
      n,
      ms,
      tokens
    })
  }
}
test().catch(e => {
  console.error(e);
  process.exitCode = 1
})
