// Drive a local headless Edge or Chrome over the DevTools protocol, using only Node
// built-ins (Node 22+ has a global WebSocket). Makes the README media and checks for
// console errors. Not part of the app or the test suite. Serve docs/ first:
//   python -m http.server 8765 --bind 127.0.0.1 --directory docs
//
// node tools/capture.mjs shot <url> <out.png> [width] [height] [scale]   (env SETUP=js, DARK=1, FULL=1)
// node tools/capture.mjs hero <url> <outdir>                             (frames for the GIF)
// node tools/capture.mjs interact <url>                                  (input smoke test)
//
// GIF: hero frames at 1280x720, then ffmpeg at 12 fps:
//   ffmpeg -framerate 12 -i f%04d.png -vf "scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=bayer:bayer_scale=4" hero.gif
import { spawn } from 'node:child_process';
import { mkdirSync, writeFileSync, existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const env = process.env;
const BROWSERS = [
  env.BROWSER,
  ...[env['ProgramFiles(x86)'], env.ProgramFiles, env.LOCALAPPDATA].filter(Boolean).flatMap((root) => [
    join(root, 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
    join(root, 'Google', 'Chrome', 'Application', 'chrome.exe'),
  ]),
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
].filter(Boolean);

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function launch(width, height) {
  const exe = BROWSERS.find((p) => existsSync(p));
  if (!exe) throw new Error('no Chromium-based browser found; set BROWSER');
  const port = 9300 + Math.floor(Math.random() * 500);
  const profile = mkdtempSync(join(tmpdir(), 're-cap-'));
  const args = [
    '--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
    '--hide-scrollbars', '--no-first-run', '--no-default-browser-check', `--window-size=${width},${height}`,
    'about:blank',
  ];
  const proc = spawn(exe, args, { stdio: 'ignore' });
  let ws;
  for (let i = 0; i < 60; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      const page = list.find((t) => t.type === 'page');
      if (page) { ws = page.webSocketDebuggerUrl; break; }
    } catch { /* not up yet */ }
    await sleep(150);
  }
  if (!ws) { proc.kill(); throw new Error('browser did not start'); }
  const sock = new WebSocket(ws);
  await new Promise((res, rej) => { sock.onopen = res; sock.onerror = rej; });
  let id = 0;
  const pending = new Map();
  const errors = [];
  sock.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      const { res, rej } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) rej(new Error(msg.error.message)); else res(msg.result);
    } else if (msg.method === 'Runtime.exceptionThrown') {
      errors.push(`exception: ${msg.params.exceptionDetails.exception?.description ?? msg.params.exceptionDetails.text}`);
    } else if (msg.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(msg.params.type)) {
      errors.push(`console.${msg.params.type}: ${msg.params.args.map((a) => a.value ?? a.description).join(' ')}`);
    } else if (msg.method === 'Log.entryAdded' && msg.params.entry.level === 'error') {
      errors.push(`log: ${msg.params.entry.text} ${msg.params.entry.url ?? ''}`);
    }
  };
  const send = (method, params = {}) => new Promise((res, rej) => {
    const mid = ++id;
    pending.set(mid, { res, rej });
    sock.send(JSON.stringify({ id: mid, method, params }));
  });
  await send('Runtime.enable');
  await send('Log.enable');
  await send('Page.enable');
  const close = async () => {
    try { await send('Browser.close'); } catch { /* already gone */ }
    sock.close();
    await sleep(300);
    proc.kill();
    try { rmSync(profile, { recursive: true, force: true }); } catch { /* locked, harmless */ }
  };
  return { send, close, errors };
}

async function open(b, url, width, height, scale = 1) {
  const mobile = width < 600;
  await b.send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: scale, mobile });
  if (mobile) await b.send('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 5 });
  await b.send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: env.DARK === '1' ? 'dark' : 'light' }] });
  await b.send('Page.navigate', { url });
  for (let i = 0; i < 200; i++) {
    const r = await b.send('Runtime.evaluate', { expression: 'document.documentElement.dataset.ready === "1"', returnByValue: true });
    if (r.result.value) break;
    await sleep(100);
  }
  await sleep(400);
}

const evaluate = async (b, expression) => {
  const r = await b.send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(`eval failed: ${r.exceptionDetails.exception?.description ?? r.exceptionDetails.text}`);
  return r.result.value;
};

async function shot(b, out) {
  const r = await b.send('Page.captureScreenshot', { format: 'png' });
  writeFileSync(out, Buffer.from(r.data, 'base64'));
}

const mouse = (b, type, x, y, buttons = 0) => b.send('Input.dispatchMouseEvent', { type, x, y, button: type === 'mouseMoved' ? 'none' : 'left', buttons, clickCount: 1 });
const key = async (b, k) => {
  await b.send('Input.dispatchKeyEvent', { type: 'keyDown', key: k, text: k.length === 1 ? k : undefined });
  await b.send('Input.dispatchKeyEvent', { type: 'keyUp', key: k });
};
const [mode, url, ...rest] = process.argv.slice(2);
const report = (b) => console.log(b.errors.length ? b.errors.join('\n') : 'no console errors');
if (mode === 'shot') {
  const [out, w = '1280', h = '720', scale = '1'] = rest;
  const b = await launch(Number(w), Number(h));
  await open(b, url, Number(w), Number(h), Number(scale));
  if (env.SETUP) { await evaluate(b, env.SETUP); await sleep(Number(env.WAIT ?? 700)); }
  if (env.FULL === '1') {
    const H = await evaluate(b, 'Math.ceil(document.documentElement.scrollHeight)');
    await b.send('Emulation.setDeviceMetricsOverride', { width: Number(w), height: H, deviceScaleFactor: Number(scale), mobile: Number(w) < 600 });
    await sleep(500);
  }
  await shot(b, out);
  if (env.EVAL) console.log('eval:', await evaluate(b, env.EVAL));
  report(b);
  await b.close();
} else if (mode === 'hero') {
  // overview, the k curve, the leaderboard switching metric, the failure groups, a split
  // question with its ranked chunks and the boundary that cuts its answer
  const [outdir] = rest;
  mkdirSync(outdir, { recursive: true });
  const W = 1280;
  const H = 720;
  const b = await launch(W, H);
  await open(b, url, W, H);
  // TAIL=N resumes at the failures view and numbers frames from N, for a run cut short
  const tail = env.TAIL !== undefined;
  let k = Number(env.TAIL ?? 0);
  const frame = async (n = 1) => { for (let i = 0; i < n; i++) await shot(b, join(outdir, `f${String(k++).padStart(4, '0')}.png`)); };
  const ease = (x) => (x < 0.5 ? 2 * x * x : 1 - (-2 * x + 2) ** 2 / 2);
  const scrollEl = async (sel, from, to, n) => { for (let i = 1; i <= n; i++) { await evaluate(b, `(${sel}).scrollTop = ${from + (to - from) * ease(i / n)}`); await sleep(25); await frame(); } };
  const glide = async (x0, y0, x1, y1, n = 6) => { for (let i = 1; i <= n; i++) { await mouse(b, 'mouseMoved', x0 + (x1 - x0) * ease(i / n), y0 + (y1 - y0) * ease(i / n)); await sleep(25); await frame(); } };
  const click = async (x, y) => { await mouse(b, 'mousePressed', x, y, 1); await mouse(b, 'mouseReleased', x, y); };
  const center = (sel) => evaluate(b, `(() => { const r = document.querySelector(${JSON.stringify(sel)}).getBoundingClientRect(); return { x: r.left + r.width / 2, y: r.top + r.height / 2 }; })()`);
  let p;
  if (tail) {
    await evaluate(b, 'location.hash = "failures"');
    await sleep(800);
    p = await center('.dock button[data-view="failures"]');
  } else {
  await frame(16);
  for (let i = 1; i <= 12; i++) { await evaluate(b, `scrollTo(0, ${330 * ease(i / 12)})`); await sleep(25); await frame(); }
  await frame(14);
  for (let i = 1; i <= 8; i++) { await evaluate(b, `scrollTo(0, ${330 * (1 - ease(i / 8))})`); await sleep(25); await frame(); }
  p = await center('.dock button[data-view="leaderboard"]');
  await glide(640, 400, p.x, p.y, 8);
  await click(p.x, p.y);
  await sleep(500);
  await frame(12);
  p = await center('[data-seg="metric"] button[data-v="ndcg"]');
  await glide(640, 600, p.x, p.y, 6);
  await click(p.x, p.y);
  await sleep(400);
  await frame(10);
  const p2 = await center('[data-seg="k"] button[data-v="10"]');
  await glide(p.x, p.y, p2.x, p2.y, 5);
  await click(p2.x, p2.y);
  await sleep(400);
  await frame(10);
  p = await center('.dock button[data-view="failures"]');
  await glide(p2.x, p2.y, p.x, p.y, 7);
  await click(p.x, p.y);
  await sleep(550);
  await frame(12);
  }
  const c = await center('.cause[data-cause="distractor"]');
  await glide(p.x, p.y, c.x, c.y, 6);
  await click(c.x, c.y);
  await sleep(350);
  await frame(8);
  const s = await center('.cause[data-cause="split"]');
  await glide(c.x, c.y, s.x, s.y, 6);
  await click(s.x, s.y);
  await sleep(350);
  await frame(6);
  const q = await center('.qlist li:first-child button');
  await glide(s.x, s.y, q.x, q.y, 6);
  await click(q.x, q.y);
  await sleep(600);
  await frame(16);
  const max = await evaluate(b, "document.getElementById('sheet').scrollHeight - document.getElementById('sheet').clientHeight");
  await scrollEl("document.getElementById('sheet')", 0, Math.min(620, max), 14);
  await frame(10);
  await scrollEl("document.getElementById('sheet')", Math.min(620, max), max, 16);
  await frame(24);
  await evaluate(b, 'window.__re.closeSheet(); location.hash = "grid"');
  await sleep(600);
  await frame(16);
  console.log(`${k} frames`);
  report(b);
  await b.close();
} else if (mode === 'interact') {
  const [w = '1280', h = '800'] = rest;
  const b = await launch(Number(w), Number(h));
  await open(b, url, Number(w), Number(h));
  const res = await evaluate(b, `(async () => {
    const wait = (ms) => new Promise((r) => setTimeout(r, ms));
    const out = {};
    for (const v of ['leaderboard', 'grid', 'failures', 'questions', 'method', 'overview']) {
      document.querySelector('.dock button[data-view="' + v + '"]').click();
      await wait(250);
      out[v] = document.querySelector('#stage').innerText.length;
      out[v + '_overflow'] = document.documentElement.scrollWidth > innerWidth + 1;
    }
    location.hash = 'leaderboard'; await wait(250);
    for (const m of ['recall', 'precision', 'mrr', 'ndcg', 'hit', 'span', 'answered']) { document.querySelector('[data-seg="metric"] button[data-v="' + m + '"]').click(); await wait(40); }
    for (const k of ['1', '3', '10', '5']) { document.querySelector('[data-seg="k"] button[data-v="' + k + '"]').click(); await wait(40); }
    for (const s of ['name', 'recall', 'rank', 'rank']) { document.querySelector('[data-sort="' + s + '"]').click(); await wait(40); }
    out.rows = document.querySelectorAll('tbody tr').length;
    location.hash = 'questions'; await wait(250);
    document.querySelector('[data-seg="only"] button[data-v="missed"]').click(); await wait(80);
    out.missedRows = document.querySelectorAll('tbody tr').length;
    document.querySelector('[data-seg="only"] button[data-v="all"]').click(); await wait(80);
    const q = document.getElementById('q'); q.value = 'gasket'; q.dispatchEvent(new Event('input')); await wait(200);
    out.filtered = document.querySelectorAll('tbody tr').length;
    q.value = ''; q.dispatchEvent(new Event('input')); await wait(200);
    for (const qq of window.__re.R.questions) { window.__re.openQ(qq.id); }
    for (const c of window.__re.R.configs) { window.__re.openQ('q150', c.id); }
    out.sheetOpen = document.getElementById('sheet').classList.contains('on');
    out.cuts = document.querySelectorAll('#sheet .cb.cut').length;
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' })); await wait(100);
    out.sheetClosed = !document.getElementById('sheet').classList.contains('on');
    document.getElementById('theme').click(); await wait(150);
    out.theme = document.documentElement.dataset.theme;
    location.hash = 'q/q010'; await wait(300);
    out.deepLink = document.getElementById('sheet').classList.contains('on');
    return JSON.stringify(out);
  })()`);
  console.log('state:', res);
  report(b);
  await b.close();
} else {
  console.error('usage: capture.mjs shot|hero|interact <url> ...');
  process.exit(2);
}
