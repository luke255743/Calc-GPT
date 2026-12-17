/* Calc-GPT · FP32 autoregressive decoder. One independent cache per request. */
(function(root) {
  'use strict';
  const D = 192,
    H = 6,
    S = 32,
    L = 6,
    CTX = 256,
    V = "0123456789+-*/=.()%~:;!@";
  const F = Float32Array;
  const hash = "0344c1f6d09e9562c4e7b52aa68f8262d4092aeea90cfa13b2df4f15a17ee091";

  function norm(x, w, b) {
    let m = 0,
      z = 0;
    for (let i = 0; i < D; i++) {
      m += x[i];
      z += x[i] * x[i]
    }
    m /= D;
    z = Math.sqrt(Math.max(0, z / D - m * m) + 1e-5);
    const y = new F(D);
    for (let i = 0; i < D; i++) y[i] = (x[i] - m) / z * w[i] + b[i];
    return y;
  }

  function gelu(x) {
    const a = Math.abs(x) / Math.SQRT2,
      t = 1 / (1 + .3275911 * a);
    const e = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - .284496736) * t +
      .254829592) * t * Math.exp(-a * a);
    return .5 * x * (1 + (x < 0 ? -e : e));
  }
  async function load(bytes, wasm) {
    if (bytes.byteLength !== 9740260) throw Error('size');
    if (root.crypto?.subtle) {
      const digest = await root.crypto.subtle.digest('SHA-256', bytes);
      if (Array.from(new Uint8Array(digest), n => n.toString(16).padStart(2, '0')).join('') !== hash)
        throw Error('checksum');
    }
    const dv = new DataView(bytes),
      n = dv.getUint32(0, true),
      off = n + 8;
    if (dv.getUint32(4, true) !== 0 || off > 64000) throw Error('header');
    const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 8, n)));
    const weights = {};
    for (const [k, v] of Object.entries(meta)) {
      if (k === '__metadata__') continue;
      const [a, b] = v.data_offsets;
      if (v.dtype !== 'F32' || (b - a) !== 4 * v.shape.reduce((x, y) => x * y, 1)) throw Error('tensor');
      weights[k] = new F(bytes, off + a, (b - a) / 4);
    }
    if (Object.keys(weights).length !== 78) throw Error('tensor count');
    let compute = null,
      mem = null;
    const base = 262144,
      xp = 131072,
      yp = 147456;
    if (wasm && typeof WebAssembly !== 'undefined') {
      try {
        const {
          instance
        } = await WebAssembly.instantiate(wasm, {});
        const {
          memory,
          project
        } = instance.exports;
        memory.grow(Math.ceil((base + bytes.byteLength) / 65536) - memory.buffer.byteLength / 65536);
        new Uint8Array(memory.buffer, base).set(new Uint8Array(bytes));
        mem = new F(memory.buffer);
        compute = project;
      } catch (_) {
        compute = null
      }
    }
    const block = Array.from({
      length: L
    }, (_, i) => {
      const w = {};
      for (const k of ['n1', 'n2', 'qkv', 'o', 'f1', 'f2']) {
        w[k] = [weights['blocks.' + i + '.' + k + '.weight'], weights['blocks.' + i + '.' + k +
          '.bias']];
      }
      return w;
    });

    function linear(x, w, b) {
      const y = new F(b.length);
      if (compute) {
        mem.set(x, xp / 4);
        compute(yp, xp, base + w.byteOffset, b.length, x.length);
        for (let i = 0; i < b.length; i++) y[i] = mem[yp / 4 + i] + b[i];
      } else {
        let ix = 0;
        for (let i = 0; i < b.length; i++) {
          let z = b[i];
          for (let j = 0; j < x.length; j++) z += w[ix++] * x[j];
          y[i] = z;
        }
      }
      return y;
    }

    function step(id, t, cache) {
      let x = new F(D);
      for (let i = 0; i < D; i++) x[i] = weights['emb.weight'][id * D + i] + weights['pos.weight'][t * D +
        i
      ];
      for (let l = 0; l < L; l++) {
        const w = block[l],
          q = linear(norm(x, ...w.n1), ...w.qkv);
        const kv = cache[l];
        kv.set(q.subarray(D), t * 2 * D);
        const a = new F(D),
          score = new Float64Array(t + 1);
        for (let h = 0; h < H; h++) {
          const start = h * S;
          let top = -Infinity;
          for (let j = 0; j <= t; j++) {
            let z = 0;
            const ofs = j * 2 * D + start;
            for (let i = 0; i < S; i++) z += q[start + i] * kv[ofs + i];
            score[j] = z / Math.sqrt(S);
            top = Math.max(top, score[j]);
          }
          let sum = 0;
          for (let j = 0; j <= t; j++) {
            score[j] = Math.exp(score[j] - top);
            sum += score[j]
          }
          for (let j = 0; j <= t; j++) {
            const alpha = score[j] / sum,
              ofs = j * 2 * D + D + start;
            for (let i = 0; i < S; i++) a[start + i] += alpha * kv[ofs + i];
          }
        }
        const o = linear(a, ...w.o);
        for (let i = 0; i < D; i++) x[i] += o[i];
        const hidden = linear(norm(x, ...w.n2), ...w.f1);
        for (let i = 0; i < hidden.length; i++) hidden[i] = gelu(hidden[i]);
        const y = linear(hidden, ...w.f2);
        for (let i = 0; i < D; i++) x[i] += y[i];
      }
      const logit = linear(norm(x, weights['norm.weight'], weights['norm.bias']), weights['head.weight'],
        weights['head.bias']);
      let best = 0;
      for (let i = 1; i < logit.length; i++)
        if (logit[i] > logit[best]) best = i;
      return best;
    }
    async function run(q, mode, emit, yieldUI = false, stopped = () => false) {
      if (!/^[0-9+*/.()\-]+$/.test(q) || q.length > 80 || !['instant', 'thinking'].includes(mode))
      throw Error('input');
      const start = performance.now(),
        think = mode === 'thinking';
      const prompt = [25, ...Array.from(q + (think ? '=!' : '=@'), s => V.indexOf(s))];
      const cache = Array.from({
        length: L
      }, () => new F(CTX * D * 2));
      let pos = 0,
        next, raw = '',
        ended = false,
        last = start,
        firstMs = null;
      const budget = Math.min(think ? 160 : 16, CTX - prompt.length);
      for (let j = 0; j < prompt.length + budget - 1; j++) {
        if (stopped()) return;
        next = step(j < prompt.length ? prompt[j] : next, pos++, cache);
        if (j >= prompt.length - 1) {
          if (next === 26) {
            ended = true;
            break
          }
          raw += V[next] ?? '?';
          const ms = performance.now() - start;
          if (firstMs === null) firstMs = ms;
          emit({
            type: 'token',
            raw,
            ms,
            count: raw.length
          });
        }
        if (yieldUI && performance.now() - last > 10) {
          await new Promise(r => setTimeout(r, 0));
          last = performance.now();
        }
      }
      return {
        type: 'done',
        raw,
        ended,
        ms: performance.now() - start,
        firstMs,
        count: raw.length
      };
    }
    return {
      run,
      backend: compute ? 'WASM SIMD' : 'JS FP32'
    };
  }
  root.CalcEngine = {
    load
  };
  if (typeof document === 'undefined' && typeof root.postMessage === 'function') {
    let engine;
    root.onmessage = async ({
      data: d
    }) => {
      try {
        if (d.type === 'init') {
          engine = await load(d.bytes, d.wasm);
          root.postMessage({
            type: 'ready',
            backend: engine.backend
          });
        } else if (d.type === 'run') {
          const result = await engine.run(d.q, d.mode, m => root.postMessage(m));
          root.postMessage(result);
        }
      } catch (e) {
        root.postMessage({
          type: 'error',
          reason: e.message
        })
      }
    };
  }
})(globalThis);
