// FaceFlip AI engine: real face swap (same pipeline as FaceFusion), running in the browser with ONNX Runtime Web.
// 1) your photo -> ArcFace identity embedding (once)   2) every video face -> aligned crop -> swap model (HyperSwap / InSwapper)
// 3) optional GPEN detail enhancer   4) soft mask + paste back into the frame.
'use strict';
const AI = (() => {
  const HF = 'https://huggingface.co/facefusion/';
  const LOCAL = new URLSearchParams(location.search).get('models'); // for testing with local model files
  const SWAPPERS = {
    hyperswap_1b_256: { repo: 'models-3.3.0', size: 256, type: 'hyperswap', mb: 403 },
    hyperswap_1a_256: { repo: 'models-3.3.0', size: 256, type: 'hyperswap', mb: 403 },
    hyperswap_1c_256: { repo: 'models-3.3.0', size: 256, type: 'hyperswap', mb: 403 },
    inswapper_128_fp16: { repo: 'models-3.0.0', size: 128, type: 'inswapper', mb: 278 },
  };
  const ARCFACE = { file: 'arcface_w600k_r50.onnx', repo: 'models-3.0.0', mb: 174 };
  const GPEN = { file: 'gpen_bfr_256.onnx', repo: 'models-3.0.0', mb: 76 };
  // FaceFusion alignment templates (normalised 5-point positions: eye, eye, nose, mouth corner, mouth corner)
  const T_ARC112 = [[0.34191607, 0.46157411], [0.65653393, 0.45983393], [0.500225, 0.64050536], [0.37097589, 0.82469196], [0.63151696, 0.82325089]];
  const T_ARC128 = [[0.36167656, 0.40387734], [0.63696719, 0.40235469], [0.50019687, 0.56044219], [0.38710391, 0.72160547], [0.61507734, 0.72034453]];
  const CACHE = 'faceflip-models-v1';
  const st = { ready: false, ep: null, swap: null, swapIn: null, enh: null, model: null, emap: null, latent: null, srcEmbedding: null, busy: false };

  const url = (repo, file) => LOCAL ? `${LOCAL}/${file}` : `${HF}${repo}/resolve/main/${file}`;

  function loadScript(src) {
    return new Promise((res, rej) => { if (window.ort) return res(); const s = document.createElement('script'); s.src = src; s.onload = res; s.onerror = () => rej(new Error('could not load ' + src)); document.head.appendChild(s); });
  }

  // Download straight into the browser's model storage (no big copy held in page memory — phones crash otherwise).
  // Returns a handle; bytes are only read when a model is actually started.
  async function ensureModel(u, onProg) {
    let cache = null;
    try { cache = await caches.open(CACHE); const hit = await cache.match(u); if (hit) { onProg(1, 'saved on device'); return { cache, u }; } } catch (e) { cache = null; }
    const r = await fetch(u);
    if (!r.ok) throw new Error(`download failed (${r.status})`);
    const total = +r.headers.get('content-length') || 0; let got = 0;
    const tick = n => { got += n; onProg(total ? got / total : 0, (got / 1048576).toFixed(0) + (total ? ' / ' + (total / 1048576).toFixed(0) : '') + ' MB'); };
    if (cache && window.TransformStream) {
      try {
        const body = r.body.pipeThrough(new TransformStream({ transform(chunk, ctl) { tick(chunk.length); ctl.enqueue(chunk); } }));
        await cache.put(u, new Response(body, { headers: { 'content-type': 'application/octet-stream' } }));
        if (await cache.match(u)) return { cache, u };
      } catch (e) { console.warn('cache store failed, keeping in memory', e); }
      got = 0; return { buf: await toBuffer(await fetch(u), total, tick) };
    }
    return { buf: await toBuffer(r, total, tick) };
  }
  async function toBuffer(r, total, tick) {
    const reader = r.body.getReader(), parts = []; let got = 0, buf = total ? new Uint8Array(total) : null;
    for (;;) { const { done, value } = await reader.read(); if (done) break;
      if (buf && got + value.length <= total) buf.set(value, got); else { if (buf) { parts.push(buf.subarray(0, got)); buf = null; } parts.push(value); }
      got += value.length; tick(value.length); }
    if (!buf || got !== total) { const all = new Uint8Array(got); let o = 0; for (const p of (buf ? [buf.subarray(0, got)] : parts)) { all.set(p, o); o += p.length; } buf = all; }
    return buf;
  }
  async function bytes(h) { if (h.buf) return h.buf; const res = await h.cache.match(h.u); if (!res) throw new Error('model missing from storage — reload the AI engine'); return new Uint8Array(await res.arrayBuffer()); }

  async function pickEP() {
    try { if (navigator.gpu) { const a = await navigator.gpu.requestAdapter(); if (a) return 'webgpu'; } } catch (e) {}
    return 'wasm';
  }
  async function session(buf) {
    const opt = ep => ({ executionProviders: [ep], graphOptimizationLevel: 'all' });
    try { return await ort.InferenceSession.create(buf, opt(st.ep)); }
    catch (e) { if (st.ep === 'webgpu') { console.warn('WebGPU failed, using CPU', e); st.ep = 'wasm'; return await ort.InferenceSession.create(buf, opt('wasm')); } throw e; }
  }

  // ---- tiny ONNX protobuf reader: InSwapper needs the last initializer ("emap", 512x512) of its graph ----
  function varint(u8, p) { let x = 0, s = 1, b; do { b = u8[p.i++]; x += (b & 127) * s; s *= 128; } while (b & 128); return x; }
  function* fields(u8, start, end) {
    const p = { i: start };
    while (p.i < end) {
      const key = varint(u8, p), f = Math.floor(key / 8), w = key & 7;
      if (w === 0) yield { f, w, v: varint(u8, p) };
      else if (w === 2) { const len = varint(u8, p), s = p.i; p.i += len; yield { f, w, s, e: p.i }; }
      else if (w === 5) { p.i += 4; } else if (w === 1) { p.i += 8; } else throw new Error('bad protobuf');
    }
  }
  function half(h) { const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 31, m = h & 1023; return e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15); }
  function readEmap(u8) {
    let graph = null; for (const x of fields(u8, 0, u8.length)) if (x.f === 7 && x.w === 2) graph = x;
    if (!graph) throw new Error('no graph');
    let last = null; for (const x of fields(u8, graph.s, graph.e)) if (x.f === 5 && x.w === 2) last = x;
    let type = 1, raw = null, floats = null; const dims = [];
    for (const x of fields(u8, last.s, last.e)) {
      if (x.f === 1 && x.w === 0) dims.push(x.v);
      else if (x.f === 1 && x.w === 2) { const p = { i: x.s }; while (p.i < x.e) dims.push(varint(u8, p)); }
      else if (x.f === 2) type = x.v;
      else if (x.f === 9) raw = u8.subarray(x.s, x.e);
      else if (x.f === 4 && x.w === 2) floats = new Float32Array(u8.slice(x.s, x.e).buffer);
    }
    const n = dims.reduce((a, b) => a * b, 1), out = new Float32Array(n);
    if (floats) out.set(floats.subarray(0, n));
    else if (type === 1) out.set(new Float32Array(raw.slice().buffer));
    else if (type === 10) { const h = new Uint16Array(raw.slice().buffer); for (let i = 0; i < n; i++) out[i] = half(h[i]); }
    else throw new Error('emap type ' + type);
    if (dims[0] !== 512 || dims[1] !== 512) throw new Error('unexpected emap ' + dims);
    return out;
  }

  // ---- geometry ----
  // best similarity transform (scale, rotation, shift) mapping src points onto dst points; returns [a,b,c,d,e,f] for canvas setTransform
  function similarity(src, dst) {
    const n = src.length; let sx = 0, sy = 0, dx = 0, dy = 0;
    for (let i = 0; i < n; i++) { sx += src[i][0]; sy += src[i][1]; dx += dst[i][0]; dy += dst[i][1]; }
    sx /= n; sy /= n; dx /= n; dy /= n;
    let num1 = 0, num2 = 0, den = 0;
    for (let i = 0; i < n; i++) { const ax = src[i][0] - sx, ay = src[i][1] - sy, bx = dst[i][0] - dx, by = dst[i][1] - dy; num1 += ax * bx + ay * by; num2 += ax * by - ay * bx; den += ax * ax + ay * ay; }
    const a = num1 / den, b = num2 / den; // [a -b; b a]
    return [a, b, -b, a, dx - (a * sx - b * sy), dy - (b * sx + a * sy)];
  }
  function invert(m) { const [a, b, c, d, e, f] = m, det = a * d - b * c; return [d / det, -b / det, -c / det, a / det, (c * f - d * e) / det, (b * e - a * f) / det]; }
  // 5 key points from the 468-point face mesh (image-left eye first, like InsightFace)
  function five(xy, W, H) {
    const P = i => [xy[2 * i] * W, xy[2 * i + 1] * H], avg = ids => { let x = 0, y = 0; for (const i of ids) { const p = P(i); x += p[0]; y += p[1]; } return [x / ids.length, y / ids.length]; };
    return [avg([33, 133, 159, 145, 160, 144, 158, 153]), avg([263, 362, 386, 374, 387, 373, 385, 380]), P(4), P(61), P(291)];
  }

  // ---- image <-> tensor ----
  const canv = n => { const c = document.createElement('canvas'); c.width = c.height = n; return c; };
  const crops = {};
  function cropOf(n) { return crops[n] || (crops[n] = { c: canv(n), x: null }); }
  function warp(img, m, n) {
    const o = cropOf(n); o.x = o.x || o.c.getContext('2d', { willReadFrequently: true });
    o.x.setTransform(1, 0, 0, 1, 0, 0); o.x.fillStyle = '#000'; o.x.fillRect(0, 0, n, n);
    o.x.setTransform(...m); o.x.imageSmoothingQuality = 'high'; o.x.drawImage(img, 0, 0); o.x.setTransform(1, 0, 0, 1, 0, 0);
    return o.x.getImageData(0, 0, n, n);
  }
  function toTensor(id, n, mul, add) { // NCHW RGB, value*mul+add
    const d = id.data, t = new Float32Array(3 * n * n), p = n * n;
    for (let i = 0; i < p; i++) { t[i] = d[4 * i] * mul + add; t[p + i] = d[4 * i + 1] * mul + add; t[2 * p + i] = d[4 * i + 2] * mul + add; }
    return new ort.Tensor('float32', t, [1, 3, n, n]);
  }
  const f32 = t => t.type === 'float16' ? Float32Array.from(t.data, half) : t.data;

  // ---- masks ----
  const boxMasks = {};
  function gaussBlur(m, n, sigma) {
    if (sigma < 0.5) return m; const r = Math.ceil(sigma * 3), k = []; let s = 0; for (let i = -r; i <= r; i++) { const v = Math.exp(-i * i / (2 * sigma * sigma)); k.push(v); s += v; } for (let i = 0; i < k.length; i++) k[i] /= s;
    const tmp = new Float32Array(n * n), out = new Float32Array(n * n);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { let a = 0; for (let j = -r; j <= r; j++) { const xx = Math.min(n - 1, Math.max(0, x + j)); a += m[y * n + xx] * k[j + r]; } tmp[y * n + x] = a; }
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { let a = 0; for (let j = -r; j <= r; j++) { const yy = Math.min(n - 1, Math.max(0, y + j)); a += tmp[yy * n + x] * k[j + r]; } out[y * n + x] = a; }
    return out;
  }
  function boxMask(n, blur) { // FaceFusion create_box_mask with padding 0
    const key = n + ':' + blur; if (boxMasks[key]) return boxMasks[key];
    const amt = Math.floor(n * 0.5 * blur), area = Math.max(Math.floor(amt / 2), 1), m = new Float32Array(n * n);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) m[y * n + x] = (y < area || y >= n - area || x < area || x >= n - area) ? 0 : 1;
    return boxMasks[key] = amt > 0 ? gaussBlur(m, n, amt * 0.25) : m;
  }
  const ovalCanvas = {};
  function ovalMask(xy, W, H, m, n, ring, grow, feather) { // face outline from the mesh, slightly enlarged, softened
    const o = ovalCanvas[n] || (ovalCanvas[n] = canv(n)), x = o.getContext('2d', { willReadFrequently: true });
    const pts = ring.map(i => { const X = xy[2 * i] * W, Y = xy[2 * i + 1] * H; return [m[0] * X + m[2] * Y + m[4], m[1] * X + m[3] * Y + m[5]]; });
    let cx = 0, cy = 0; for (const p of pts) { cx += p[0]; cy += p[1]; } cx /= pts.length; cy /= pts.length;
    x.clearRect(0, 0, n, n); x.fillStyle = '#fff'; x.beginPath();
    pts.forEach((p, i) => { const X = cx + (p[0] - cx) * grow, Y = cy + (p[1] - cy) * (grow + 0.06) - (p[1] < cy ? n * 0.04 : 0); i ? x.lineTo(X, Y) : x.moveTo(X, Y); });
    x.closePath(); x.fill();
    const d = x.getImageData(0, 0, n, n).data, mm = new Float32Array(n * n); for (let i = 0; i < n * n; i++) mm[i] = d[4 * i] / 255;
    return gaussBlur(mm, n, feather * n);
  }

  // ---- public API ----
  async function start(opts, onStatus) {
    const model = SWAPPERS[opts.model]; if (!model) throw new Error('unknown model');
    onStatus('Loading AI runtime…', 0);
    await loadScript((window.FF_BASE||'') + 'ort/ort.min.js');
    ort.env.wasm.wasmPaths = new URL((window.FF_BASE||'') + 'ort/', location.href).href;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
    st.ep = await pickEP();
    const list = [['arc', ARCFACE.repo, ARCFACE.file, ARCFACE.mb], ['swap', model.repo, opts.model + '.onnx', model.mb]];
    if (opts.enhance) list.push(['enh', GPEN.repo, GPEN.file, GPEN.mb]);
    const totalMb = list.reduce((a, x) => a + x[3], 0); let doneMb = 0;
    if (st.swap && st.model !== opts.model) { try { await st.swap.release(); } catch (e) {} st.swap = null; }
    if (!opts.enhance && st.enh) { try { await st.enh.release(); } catch (e) {} st.enh = null; }
    // 1) download everything to device storage first
    const handles = {};
    for (const [key, repo, file, mb] of list) {
      handles[key] = await ensureModel(url(repo, file), (p, t) => onStatus(`Downloading ${file} · ${t}`, (doneMb + p * mb) / totalMb * 0.85));
      doneMb += mb;
    }
    st.arcHandle = handles.arc;
    // 2) start the models one at a time
    if (!st.swap) { onStatus('Starting face swap model…', 0.88); let b = await bytes(handles.swap);
      st.emap = model.type === 'inswapper' ? readEmap(b) : null; st.swap = await session(b); b = null; st.model = opts.model; st.swapIn = st.swap.inputNames; }
    if (opts.enhance && !st.enh) { onStatus('Starting detail enhancer…', 0.95); let b = await bytes(handles.enh); st.enh = await session(b); b = null; }
    st.ready = true; st.latent = null;
    onStatus('AI engine ready (' + (st.ep === 'webgpu' ? 'GPU' : 'CPU — slow') + ')', 1);
    return st.ep;
  }

  // identity of your photo: ArcFace on a 112x112 aligned crop
  async function setSource(img, xy, W, H) {
    if (!st.ready) return;
    let b = await bytes(st.arcHandle); const arc = await session(b); b = null;
    try {
      const pts = five(xy, W, H), m = similarity(pts, T_ARC112.map(p => [p[0] * 112, p[1] * 112]));
      const t = toTensor(warp(img, m, 112), 112, 1 / 127.5, -1);
      const out = await arc.run({ [arc.inputNames[0]]: t });
      const e = Float32Array.from(f32(out[arc.outputNames[0]]));
      st.srcEmbedding = e; st.latent = null;
    } finally { try { await arc.release(); } catch (e) {} }
  }
  function latent() {
    if (st.latent && st.latentFor === st.model) return st.latent;
    const e = st.srcEmbedding; let nrm = 0; for (const v of e) nrm += v * v; nrm = Math.sqrt(nrm);
    let L = new Float32Array(512);
    if (SWAPPERS[st.model].type === 'inswapper') { for (let j = 0; j < 512; j++) { let a = 0; for (let i = 0; i < 512; i++) a += e[i] * st.emap[i * 512 + j]; L[j] = a / nrm; } }
    else for (let i = 0; i < 512; i++) L[i] = e[i] / nrm;
    st.latent = L; st.latentFor = st.model; return L;
  }

  // swap one face in place on ctx (frame already drawn there). xy = 468 normalised landmarks of the target face.
  async function swapFace(ctx, frameImg, xy, W, H, o) {
    const mdl = SWAPPERS[st.model], n = mdl.size, pts = five(xy, W, H);
    const m = similarity(pts, T_ARC128.map(p => [p[0] * n, p[1] * n]));
    const crop = warp(frameImg, m, n);
    const isHyper = mdl.type === 'hyperswap';
    const target = isHyper ? toTensor(crop, n, 1 / 127.5, -1) : toTensor(crop, n, 1 / 255, 0);
    const feeds = {}; const names = st.swapIn;
    const srcName = names.find(x => /source/i.test(x)) || names[0], tgtName = names.find(x => /target/i.test(x)) || names[1];
    feeds[srcName] = new ort.Tensor('float32', latent(), [1, 512]); feeds[tgtName] = target;
    const res = await st.swap.run(feeds), outT = res[st.swap.outputNames[0]], out = f32(outT);
    // result as RGB 0..1 at size N (256 if we enhance or model is 256)
    const N = 256, p = n * n; let rgb = new Float32Array(3 * N * N);
    const val = (c, i) => { const v = out[c * p + i]; return isHyper ? v * 0.5 + 0.5 : v; };
    if (n === N) { for (let c = 0; c < 3; c++) for (let i = 0; i < p; i++) rgb[c * p + i] = Math.min(1, Math.max(0, val(c, i))); }
    else { const k = n / N; for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const sx = Math.min(n - 1.001, Math.max(0, (x + .5) * k - .5)), sy = Math.min(n - 1.001, Math.max(0, (y + .5) * k - .5)), x0 = sx | 0, y0 = sy | 0, fx = sx - x0, fy = sy - y0;
      for (let c = 0; c < 3; c++) { const g = (xx, yy) => Math.min(1, Math.max(0, val(c, yy * n + xx))); rgb[c * N * N + y * N + x] = (g(x0, y0) * (1 - fx) + g(x0 + 1, y0) * fx) * (1 - fy) + (g(x0, y0 + 1) * (1 - fx) + g(x0 + 1, y0 + 1) * fx) * fy; } } }
    if (st.enh && o.enhance > 0) { // GPEN works on the same arcface_128 alignment at 256
      const t = new Float32Array(rgb.length); for (let i = 0; i < t.length; i++) t[i] = rgb[i] * 2 - 1;
      const fe = { [st.enh.inputNames[0]]: new ort.Tensor('float32', t, [1, 3, N, N]) };
      if (st.enh.inputNames.includes('weight')) fe.weight = new ort.Tensor('float64', Float64Array.from([1]), [1]);
      const eo = f32((await st.enh.run(fe))[st.enh.outputNames[0]]), b = o.enhance;
      for (let i = 0; i < rgb.length; i++) rgb[i] = rgb[i] * (1 - b) + (Math.min(1, Math.max(-1, eo[i])) + 1) / 2 * b;
    }
    // mask: FaceFusion box mask (blur 0.3) combined with a softened face outline
    const mN = m.map((v, i) => i < 4 ? v * N / n : v * N / n);
    const box = boxMask(N, o.blur), ov = o.ring ? ovalMask(xy, W, H, mN, N, o.ring, 1.1, 0.03) : null;
    const pc = cropOf('paste' + N); if (!pc.c.width || pc.c.width !== N) { pc.c.width = pc.c.height = N; } pc.x = pc.x || pc.c.getContext('2d');
    const idata = pc.x.createImageData(N, N), d = idata.data, P = N * N;
    for (let i = 0; i < P; i++) { d[4 * i] = rgb[i] * 255; d[4 * i + 1] = rgb[P + i] * 255; d[4 * i + 2] = rgb[2 * P + i] * 255; d[4 * i + 3] = 255 * o.opacity * (ov ? Math.min(box[i], ov[i]) : box[i]); }
    pc.x.putImageData(idata, 0, 0);
    ctx.save(); ctx.setTransform(...invert(mN)); ctx.imageSmoothingQuality = 'high'; ctx.drawImage(pc.c, 0, 0); ctx.restore();
    if (o.debug) o.debug.crop = crop;
  }

  return { st, start, setSource, swapFace, SWAPPERS, ARCFACE, GPEN, five, similarity };
})();
