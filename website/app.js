'use strict';
const $ = s => document.querySelector(s),
  all = s => Array.from(document.querySelectorAll(s));
const doc = document.documentElement,
  embedded = !!window.INLINE;
const pref = (k, val) => {
  try {
    return val === undefined ? localStorage.getItem('calc.' + k) : localStorage.setItem('calc.' + k, val)
  } catch {
    return null
  }
};
const shortCodes = ['zh', 'en', 'ja'],
  localeNames = ['zh-CN', 'en', 'ja'];
let lang = Math.max(0, shortCodes.indexOf(pref('lang') || 'zh'));
const tr = k => STRINGS[k][lang];
let mode = 'thinking',
  status = 'loading',
  backend = '',
  phase = '',
  ind = false,
  progress = 0,
  runner = null,
  version = 0,
  active = false,
  raw = '',
  ended = false,
  workerUsed = false;

function theme(value) {
  doc.dataset.theme = value === 'dark' ? 'dark' : 'light';
  $('#theme use').setAttribute('href', doc.dataset.theme === 'light' ? '#moon' : '#sun');
}
theme(pref('theme') || 'light');
$('#theme').onclick = () => {
  theme(doc.dataset.theme === 'light' ? 'dark' : 'light');
  pref('theme', doc.dataset.theme)
};
const data = window.RELEASE;

function refreshStats() {
  const vals = ind ? data.test : data.orig;
  $('#old').setAttribute('aria-pressed', !ind);
  $('#new').setAttribute('aria-pressed', ind);
  $('#scores').replaceChildren();
  $('#bars').replaceChildren();
  const names = tr('categories').split('|');
  const modes = ['instant', 'thinking'];
  const pct = (a, n = 2) => (a[0] / a[1] * 100).toFixed(n) + '%';
  const rows = Object.keys(vals).filter(k => k !== 'extra');
  for (const m of modes) {
    const sum = rows.reduce(([x, y], k) => [x + vals[k][m][0], y + vals[k][m][1]], [0, 0]);
    const block = document.createElement('div');
    block.className = 'pair';
    block.innerHTML = '<div>' + tr(m) + '<small>' + sum[0] + ' / ' + sum[1] + '</small></div><strong>' + pct(
      sum) + '</strong>';
    $('#scores').append(block)
  }
  $('#sampleNote').textContent = tr(ind ? 'indNote' : 'origNote');
  rows.forEach((k, i) => {
    const g = document.createElement('div');
    g.className = 'group';
    const a = vals[k].instant,
      b = vals[k].thinking;
    g.title = modes.map(m => tr(m) + ' ' + vals[k][m].join('/')).join(' · ');
    g.setAttribute('aria-label', names[i] + ' ' + g.title);
    g.innerHTML = '<span>' + names[i] + '</span><div><i style="width:' + pct(a) +
      '"></i><i style="width:' + pct(b) + '"></i></div><small><span>' + pct(a, ind ? 1 : 0) +
      '</span><b>' + pct(b, ind ? 1 : 0) + '</b></small>';
    $('#bars').append(g)
  });
}

function statusText() {
  $('#status').className = 'status ' + (status === 'loaded' ? 'ready' : status === 'failed' ? 'error' : '');
  $('#state').textContent = tr(status) + (status === 'loaded' ? ' · ' + backend + (workerUsed ? '' : ' · ' +
    tr('slow')) : status === 'loading' ? ' ' + Math.round(progress * 100) + '%' : '');
  $('#progress').hidden = status !== 'loading';
  $('#progress').value = progress;
  $('#run span').textContent = tr(active ? 'stop' : status === 'failed' ? 'retry' : 'run');
  $('#run').disabled = !active && status === 'loading';
  $('#run svg').hidden = active;
  $('#run').classList.toggle('stopping', active);
  $('#message').textContent = phase ? tr(phase) : '';
}

function translate() {
  doc.lang = localeNames[lang];
  $('#language').value = shortCodes[lang];
  $('#locale').textContent = ['中文', 'EN', '日本語'][lang];
  document.title = 'Calc-GPT · ' + tr('one') + ' ' + tr('two') + tr('dot');
  all('[data-l]').forEach(el => el.textContent = tr(el.dataset.l));
  for (const id of ['expr', 'clear', 'theme', 'copy', 'close', 'srcTop']) {
    const el = $('#' + id);
    el.title = tr(id === 'srcTop' ? 'source' : id);
    el.setAttribute('aria-label', el.title)
  }
  $('#expr').placeholder = '30 + 27 × 3';
  $('#specs').innerHTML = tr('specs').split('|').map((name, i) => '<div><dt>' + name + '</dt><dd>' + [
    '2,433,435', '6 / 6', '192', '27 / 256'
  ][i] + '</dd></div>').join('');
  refreshStats();
  statusText();
  display();
}
$('#language').onchange = e => {
  lang = shortCodes.indexOf(e.target.value);
  pref('lang', shortCodes[lang]);
  translate()
};
$('#old').onclick = () => {
  ind = false;
  refreshStats()
};
$('#new').onclick = () => {
  ind = true;
  refreshStats()
};
$('.hint a').onclick = () => {
  $('#scope').open = true
};
if (location.hash === '#scope') $('#scope').open = true;
for (let i = 0; i < 37; i++) {
  const dot = document.createElement('i');
  dot.style.height = (12 + 77 * Math.exp(-((i - 18) ** 2) / 112) * (.58 + .42 * Math.cos(i * .86))) + '%';
  dot.style.animationDelay = (-i * .113) + 's';
  $('#plot').append(dot)
}
for (const layer of data.weights) {
  const el = document.createElement('canvas');
  el.width = el.height = 128;
  const ctx = el.getContext('2d');
  layer.forEach((k, i) => {
    ctx.fillStyle = k < 0 ? 'rgba(193,203,217,' + (-k / 100) + ')' : 'rgba(255,103,39,' + (k / 100) + ')';
    ctx.fillRect(i % 32 * 4, Math.floor(i / 32) * 4, 3, 3)
  });
  $('#strip').append(el)
}
const object = $('#object');
object.onpointermove = e => {
  if (e.pointerType !== 'mouse' || matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const b = object.getBoundingClientRect();
  object.style.setProperty('--ry', ((e.clientX - b.left) / b.width - .5) * 14 + 'deg');
  object.style.setProperty('--rx', ((e.clientY - b.top) / b.height - .5) * -10 + 'deg')
};
object.onpointerleave = () => {
  object.style.removeProperty('--ry');
  object.style.removeProperty('--rx')
};
const film = $('video');
$('#watch').onclick = () => {
  if (!film.src) film.src = 'assets/film.mp4';
  $('#movie').showModal();
  film.play().catch(() => {})
};
$('#close').onclick = () => {
  film.pause();
  $('#movie').close()
};
$('#movie').addEventListener('close', () => film.pause());
$('#movie').onclick = e => {
  if (e.target === $('#movie')) $('#close').click()
};
if (data.repo) {
  for (const el of [$('#github'), $('#srcTop')]) {
    el.href = data.repo;
    el.hidden = false;
    el.target = '_blank';
    el.rel = 'noopener noreferrer'
  }
}

function bytes(value) {
  const s = atob(value),
    b = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i);
  return b.buffer
}

function blobURL(value, type) {
  return URL.createObjectURL(new Blob([value], {
    type
  }))
}
if (embedded) {
  $('#watch').hidden = $('#offline').hidden = $('#source').hidden = $('#rows').hidden = true;
  if (!data.repo) $('#srcTop').hidden = true;
  $('#license').href = blobURL(window.INLINE.license, 'text/plain');
  $('#license').download = 'LICENSE.txt';
  $('#download .files').style.gridTemplateColumns = '1fr';
}
let fileBundle;
async function localFile() {
  if (!fileBundle) fileBundle = new Promise((ok, no) => {
    const script = document.createElement('script');
    script.src = 'portable.js';
    script.onload = () => ok(window.INLINE);
    script.onerror = no;
    document.head.append(script)
  });
  return fileBundle
}
async function weights() {
  const res = await fetch('model.safetensors');
  if (!res.ok) throw Error('weights');
  if (!res.body?.getReader) return res.arrayBuffer();
  const b = new Uint8Array(9740260),
    reader = res.body.getReader();
  let n = 0;
  for (;;) {
    const {
      value,
      done
    } = await reader.read();
    if (done) break;
    b.set(value, n);
    n += value.length;
    progress = n / b.length * .92;
    statusText()
  }
  if (n !== b.length) throw Error('size');
  return b.buffer
}
let cached;
async function resources() {
  if (cached) return cached;
  if (embedded || location.protocol === 'file:') {
    const a = window.INLINE || await localFile();
    const buffer = bytes(a.model);
    progress = .92;
    statusText();
    if (embedded) {
      $('#weights').href = blobURL(buffer, 'application/octet-stream')
    }
    cached = {
      buffer,
      wasm: bytes(a.wasm),
      source: a.worker
    }
  } else {
    const [buffer, wasm, source] = await Promise.all([weights(), fetch('runtime/kernel.wasm').then(r => r
      .ok ? r.arrayBuffer() : null).catch(() => null), fetch('runtime/engine.js').then(r => {
      if (!r.ok) throw Error('runtime');
      return r.text()
    })]);
    cached = {
      buffer,
      wasm,
      source
    }
  }
  return cached;
}
const forceJS = location.hash === '#js' || new URLSearchParams(location.search).get('backend') === 'js';
async function init() {
  const id = ++version;
  status = 'loading';
  progress = 0;
  backend = '';
  statusText();
  try {
    const r = await resources();
    if (id !== version) return;
    const wasm = forceJS ? null : r.wasm;
    let w, url;
    try {
      url = blobURL(r.source, 'text/javascript');
      w = new Worker(url);
      backend = await new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(Error('timeout')), 10000);
        w.onerror = err => {
          clearTimeout(timer);
          reject(err)
        };
        w.onmessage = ({
          data
        }) => {
          clearTimeout(timer);
          data.type === 'ready' ? resolve(data.backend) : reject(Error(data.reason))
        };
        w.postMessage({
          type: 'init',
          bytes: r.buffer,
          wasm
        });
      });
      workerUsed = true;
      w.onmessage = ({
        data
      }) => {
        if (id === version) receive(data)
      };
      w.onerror = () => {
        if (id === version) {
          terminate();
          phase = 'error';
          statusText()
        }
      };
      runner = {
        start: (q, mode) => w.postMessage({
          type: 'run',
          q,
          mode
        }),
        stop: () => w.terminate()
      };
    } catch {
      if (w) w.terminate();
      workerUsed = false;
      if (!window.CalcEngine) await new Promise((res, rej) => {
        const s = document.createElement('script');
        s.onload = res;
        s.onerror = rej;
        s.src = blobURL(r.source, 'text/javascript');
        document.head.append(s)
      });
      const engine = await window.CalcEngine.load(r.buffer, wasm);
      backend = engine.backend;
      let cancelled = false;
      runner = {
        stop: () => {
          cancelled = true
        },
        start: async (q, m) => {
          try {
            const data = await engine.run(q, m, d => {
              if (!cancelled) receive(d)
            }, true, () => cancelled);
            if (!cancelled) receive(data)
          } catch {
            if (!cancelled) receive({
              type: 'error'
            })
          }
        }
      };
    } finally {
      if (url) URL.revokeObjectURL(url)
    }
    if (id !== version) {
      runner?.stop();
      return
    }
    status = 'loaded';
    progress = 1
  } catch (e) {
    cached = null;
    status = 'failed';
    phase = 'error'
  }
  statusText()
}

function normalize(s) {
  return s.normalize('NFKC').toLowerCase().replace(/\s/g, '').replace(/dividedby|除以|わる|÷|除/g, '/').replace(
      /multipliedby|乘以|かける|times|×|乘/g, '*').replace(/加上|plus|たす|加/g, '+').replace(/减去|minus|ひく|減|减|−/g, '-')
    .replace(/等于|equals/g, '=').replace(/=+$/, '')
}

function invalid(q) {
  if (q.length > 80 || !q || /[^0-9+*/().-]/.test(q)) return 'invalid';
  const parts = q.match(/\d+(?:\.\d+)?|[()+*/-]/g) || [];
  if (parts.join('') !== q) return 'invalid';
  let depth = 0,
    needNum = true;
  for (const tok of parts) {
    if (tok === '(' && needNum) depth++;
    else if (tok === ')' && !needNum && depth) depth--;
    else if (/^\d/.test(tok) && needNum) needNum = false;
    else if (/^[+*/-]$/.test(tok) && !needNum) needNum = true;
    else return 'invalid'
  }
  if (depth || needNum) return 'invalid';
  if (/\/\(*0+(?:\.0+)?(?![\d.])/.test(q)) return 'zero';
  return ''
}
const expr = $('#expr');

function pretty(s) {
  return s.replaceAll('*', ' × ').replaceAll('/', ' ÷ ').replaceAll('+', ' + ').replaceAll('-', '−')
    .replaceAll('=', ' = ').replaceAll('~', ' ' + tr('remain') + ' ')
}

function display() {
  $('#trace').hidden = !raw;
  $('#raw').textContent = raw;
  $('#copy').disabled = !raw;
  $('#empty').hidden = !!raw || active || !!phase;
  const list = $('#steps');
  list.replaceChildren();
  let answer = raw;
  if (mode === 'thinking') {
    const at = raw.lastIndexOf('@'),
      body = at < 0 ? raw : raw.slice(0, at);
    answer = at < 0 ? '' : raw.slice(at + 1);
    for (const s of body.split(';').filter(Boolean)) {
      const li = document.createElement('li');
      li.textContent = pretty(s);
      list.append(li)
    }
  } else answer = raw.split('@').at(-1);
  $('#answer').textContent = pretty(answer);
  if (active) list.scrollTop = list.scrollHeight;
  $('#message').textContent = phase ? tr(phase) : ''
}

function reset() {
  phase = '';
  raw = '';
  ended = false;
  for (const id of ['time', 'count', 'rate']) $('#' + id).textContent = '—';
  display()
}

function lock(x) {
  active = x;
  for (const el of [expr, ...all('.modes button,#keys button,.examples button,#clear')]) el.disabled = x;
  statusText()
}
const queue = [];
let clock = 0;

function receive(d) {
  if (d.type === 'error') {
    queue.length = 0;
    phase = 'error';
    lock(false);
    display();
    return
  }
  queue.push(d);
  if (!clock) drain()
}

function drain() {
  clock = 0;
  const d = queue.shift();
  if (!d || !active) return;
  raw = d.raw;
  $('#time').textContent = d.ms.toFixed(1) + ' ms';
  $('#count').textContent = d.count;
  $('#rate').textContent = (1000 * d.count / Math.max(.001, d.ms)).toFixed(1);
  if (d.type === 'done') {
    ended = d.ended;
    phase = (!ended || !raw || raw.includes('?') || mode === 'thinking' && !raw.includes('@') || raw.endsWith(
      '@')) ? 'unfinished' : '';
    lock(false);
  } else {
    phase = '';
    clock = setTimeout(drain, matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : 23)
  }
  display()
}

function terminate() {
  clearTimeout(clock);
  clock = 0;
  queue.length = 0;
  runner?.stop();
  runner = null;
  phase = 'halt';
  lock(false);
  display();
  init()
}

function setMode(m) {
  if (active) return;
  mode = m;
  for (const id of ['instant', 'thinking']) $('#' + id).setAttribute('aria-pressed', id === m);
  reset()
}
for (const id of ['instant', 'thinking']) $('#' + id).onclick = () => setMode(id);

function submit() {
  if (active) {
    terminate();
    return
  }
  if (status === 'failed') {
    phase = '';
    init();
    return
  }
  if (status !== 'loaded') return;
  reset();
  const q = normalize(expr.value);
  phase = invalid(q);
  if (phase) {
    display();
    expr.focus();
    return
  }
  phase = 'running';
  lock(true);
  display();
  runner.start(q, mode);
  if (innerWidth < 801) $('.outputpane').scrollIntoView({
    block: 'nearest'
  })
}
$('#request').onsubmit = e => {
  e.preventDefault();
  submit()
};
expr.oninput = reset;
$('#clear').onclick = () => {
  expr.value = '';
  reset();
  expr.focus()
};
for (const key of all('#keys button')) {
  key.onmousedown = e => e.preventDefault();
  key.onclick = () => {
    expr.setRangeText(key.textContent, expr.selectionStart, expr.selectionEnd, 'end');
    expr.focus();
    reset()
  }
}
for (const el of all('.examples button')) el.onclick = () => {
  expr.value = el.textContent;
  reset();
  if (status === 'loaded') submit()
};
$('#copy').onclick = async () => {
  const s = raw;
  try {
    await navigator.clipboard.writeText(s)
  } catch {
    const ta = document.createElement('textarea');
    ta.value = s;
    document.body.append(ta);
    ta.select();
    const ok = document.execCommand('copy');
    ta.remove();
    if (!ok) {
      $('#trace').open = true;
      return
    }
  }
  if (raw === s && !active) {
    const old = phase;
    phase = 'copied';
    display();
    setTimeout(() => {
      if (phase === 'copied') {
        phase = old;
        display()
      }
    }, 1100)
  }
};
translate();
init();
