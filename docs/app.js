// Replay of a recorded run (data.js). Everything here is client-side.
(() => {
  const D = window.DEMO;
  const $ = (id) => document.getElementById(id);
  const AMBER = "#FFB020", DATA = "#7FA7C9", BORDER = "#243040";
  $("meta").textContent = `recorded ${D.recorded_at.replace("T", " ")} · ${D.machine}`;

  // ---- tiles --------------------------------------------------------------
  const P = D.pedestrians, S = D.synthetic;
  const tiles = [
    [`${P.proc_ms.p50} ms`, `detector cost per frame (p95 ${P.proc_ms.p95} ms), about ${Math.round(1000 / P.proc_ms.p50)} fps capacity`],
    [`${(P.length_s / P.wall_s).toFixed(0)}×`, `real time on the ${P.length_s.toFixed(0)} s pedestrian clip (incl. decoding + saving frames)`],
    [`${(S.accuracy.precision * 100).toFixed(0)}% / ${(S.accuracy.recall * 100).toFixed(0)}%`, "frame precision / recall on the synthetic clip with known motion"],
    [`${D.compare.first.mean} → ${D.compare.running.mean}`, "boxes per frame, first-frame vs running background (ghosts removed)"],
  ];
  $("tiles").innerHTML = tiles.map(([v, l]) => `<div class="tile"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");

  // ---- feed / player ------------------------------------------------------
  // The annotated clip is a real H.264 video (every frame, source frame rate). The readout,
  // status, stage images and timeline cursor follow the frame on screen: requestVideoFrameCallback
  // where available, else requestAnimationFrame while playing.
  let key = "pedestrians", V = P, rowAt = new Map(), shownFrame = -1, shownSample = -1;
  const video = $("frame"), seek = $("seek"), play = $("play");
  const hasRVFC = "requestVideoFrameCallback" in HTMLVideoElement.prototype;

  function sampleAt(frame) {           // last recorded stage sample at or before this frame
    let k = 0;
    V.samples.forEach((s, i) => { if (s.frame <= frame) k = i; });
    return k;
  }
  const frameNow = () => Math.min(V.frames - 1, Math.floor(video.currentTime * V.fps + 1e-3));

  function load(k) {
    key = k; V = D[k];
    rowAt = new Map(V.timeline.frame.map((f, i) => [f, i]));
    seek.max = V.frames - 1;
    setSource(k, V.video || `assets/${k}.mp4`);
    shownFrame = shownSample = -1;
    drawTimeline();
    show(0, true);
  }

  // The clips are small (2.3 MB + 0.1 MB), so they are downloaded whole and played from a blob URL:
  // that is seekable on any host, also one that ignores HTTP Range requests (seeking then fails).
  const blobs = {};
  function setSource(k, url) {
    const apply = (src) => { if (key !== k) return; video.src = src; video.playbackRate = +$("speed").value; };
    if (blobs[k]) return apply(blobs[k]);
    apply(url);                          // starts playing at once; swapped for the blob when it is in
    fetch(url).then((r) => (r.ok ? r.blob() : Promise.reject(r.status))).then((b) => {
      blobs[k] = URL.createObjectURL(b);
      if (key !== k) return;
      const t = video.currentTime, playing = !video.paused;
      apply(blobs[k]);
      video.addEventListener("loadedmetadata", () => { video.currentTime = t; if (playing) video.play(); }, { once: true });
    }).catch(() => {});                  // keep streaming the URL
  }

  function show(frame, force) {
    if (frame === shownFrame && !force) return;
    shownFrame = frame;
    const r = rowAt.has(frame) ? rowAt.get(frame) : -1;
    const k = sampleAt(frame);
    if (k !== shownSample) {           // the small stage images change only every few frames
      shownSample = k;
      $("diff").src = V.samples[k].diff; $("mask").src = V.samples[k].mask;
    }
    seek.value = frame;
    const moving = r >= 0 && V.timeline.motion[r] === 1;
    const st = $("status");
    st.textContent = moving ? "■ MOTION" : "□ STILL"; st.className = "status " + (moving ? "on" : "off");
    $("clock").textContent = `${(frame / V.fps).toFixed(1)} / ${V.length_s.toFixed(1)} s`;
    const ev = V.events.findIndex((e) => frame >= e.start_frame && frame < e.end_frame);
    $("readout").innerHTML = [
      ["frame", frame], ["objects", r >= 0 ? V.timeline.regions[r] : "-"],
      ["moving area", r >= 0 ? `${V.timeline.area[r].toLocaleString()} px²` : "-"],
      ["detector", r >= 0 ? `${V.timeline.proc_ms[r].toFixed(2)} ms` : "-"],
      ["event", ev >= 0 ? `#${ev + 1}` : "none"],
    ].map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
    const c = $("cursor");
    if (c) { const x = (1000 * frame) / V.frames; c.setAttribute("x1", x); c.setAttribute("x2", x); }
  }

  function tick() {
    show(frameNow());
    if (video.paused) return;
    if (hasRVFC) video.requestVideoFrameCallback(tick); else requestAnimationFrame(tick);
  }
  function goTo(frame) { video.currentTime = (frame + 0.5) / V.fps; show(frame); }
  video.addEventListener("play", () => { play.textContent = "❚❚ PAUSE"; tick(); });
  video.addEventListener("pause", () => { play.textContent = "▶ PLAY"; show(frameNow()); });
  video.addEventListener("seeked", () => show(frameNow()));
  video.addEventListener("click", () => (video.paused ? video.play() : video.pause()));
  play.addEventListener("click", () => (video.paused ? video.play() : video.pause()));
  $("speed").addEventListener("change", () => { video.playbackRate = +$("speed").value; });
  seek.addEventListener("input", () => { video.pause(); goTo(+seek.value); });
  const stop = () => video.pause();

  document.querySelectorAll(".seg button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".seg button").forEach((x) => x.setAttribute("aria-selected", x === b));
    stop(); load(b.dataset.src); renderEvents(); renderPerf();
  }));

  // ---- timeline (drawn once per clip; only the cursor moves) ---------------
  const W = 1000, H = 150, top = 22, bottom = 22;
  function drawTimeline() {
    const n = V.frames, x = (f) => (W * f) / n;
    const mx = Math.max(...V.timeline.area, 1), y = (a) => H - bottom - (H - bottom - top) * a / mx;
    let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" preserveAspectRatio="none" role="img" aria-label="Motion timeline">`;
    s += `<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" stroke="${DATA}" stroke-width="2"/></pattern></defs>`;
    if (V.truth) V.truth.forEach(([a, b]) => { s += `<rect x="${x(a)}" y="2" width="${x(b) - x(a)}" height="12" fill="url(#hatch)"/>`; });
    V.events.forEach((e) => { s += `<rect x="${x(e.start_frame)}" y="${top}" width="${x(e.end_frame) - x(e.start_frame)}" height="${H - bottom - top}" fill="${AMBER}" opacity=".18"/>`; });
    let d = `M0,${H - bottom}`;
    V.timeline.frame.forEach((f, i) => { d += ` L${x(f).toFixed(1)},${y(V.timeline.area[i]).toFixed(1)}`; });
    s += `<path d="${d} L${W},${H - bottom} Z" fill="${DATA}" opacity=".55"/>`;
    s += `<line x1="0" x2="${W}" y1="${H - bottom}" y2="${H - bottom}" stroke="${BORDER}"/>`;
    const tick = V.length_s > 30 ? 10 : 1;
    for (let t = 0; t <= V.length_s; t += tick) {
      const anchor = t === 0 ? "start" : t + tick > V.length_s ? "end" : "middle";
      s += `<text x="${x(t * V.fps)}" y="${H - 6}" text-anchor="${anchor}">${t}s</text>`;
    }
    s += `<line id="cursor" x1="0" x2="0" y1="${top - 4}" y2="${H - bottom}" stroke="${AMBER}" stroke-width="2" vector-effect="non-scaling-stroke"/>`;
    $("tl").innerHTML = s + "</svg>";
    $("truthLegend").innerHTML = V.truth ? `<span style="color:${DATA}">hatched strip</span> = ground truth` : "";
  }
  $("tl").addEventListener("click", (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    stop(); goTo(Math.round((V.frames - 1) * (e.clientX - r.left) / r.width));
  });

  // ---- events -------------------------------------------------------------
  function renderEvents() {
    $("evCount").textContent = `${V.events.length} event${V.events.length === 1 ? "" : "s"} · ${V.file}`;
    $("events").innerHTML = `<thead><tr><th>#</th><th>start</th><th>end</th><th>frames</th><th style="text-align:right">duration</th><th style="text-align:right">peak area</th></tr></thead><tbody>` +
      V.events.map((e, i) => `<tr data-f="${e.start_frame}"><td>${i + 1}</td><td>${(e.start_frame / V.fps).toFixed(2)} s</td><td>${(e.end_frame / V.fps).toFixed(2)} s</td>` +
        `<td>${e.start_frame}–${e.end_frame}</td><td class="num">${e.duration_s.toFixed(1)} s</td><td class="num">${Math.round(e.peak_area).toLocaleString()} px²</td></tr>`).join("") +
      "</tbody>";
    $("events").querySelectorAll("tbody tr").forEach((tr) => tr.addEventListener("click", () => { stop(); goTo(+tr.dataset.f); }));
  }

  // ---- perf -----------------------------------------------------------------
  function renderPerf() {
    const v = V.timeline.proc_ms, mx = Math.min(Math.max(...v), V.proc_ms.p95 * 3), bins = 24, w = mx / bins;
    const h = new Array(bins).fill(0);
    v.forEach((m) => { h[Math.min(bins - 1, Math.floor(m / w))]++; });
    const top = Math.max(...h), Wd = 460, Hd = 160;
    let s = `<svg viewBox="0 0 ${Wd} ${Hd}" width="100%" role="img" aria-label="Detector time histogram">`;
    h.forEach((c, i) => { const bh = (Hd - 30) * c / top;
      s += `<rect x="${10 + i * (Wd - 20) / bins}" y="${Hd - 20 - bh}" width="${(Wd - 20) / bins - 2}" height="${bh}" fill="${AMBER}" opacity=".85"><title>${(i * w).toFixed(1)}–${((i + 1) * w).toFixed(1)} ms: ${c} frames</title></rect>`; });
    const px = (ms) => 10 + (Wd - 20) * ms / mx;
    s += `<line x1="${px(V.proc_ms.p50)}" x2="${px(V.proc_ms.p50)}" y1="6" y2="${Hd - 20}" stroke="${DATA}" stroke-dasharray="4 3"/><text x="${px(V.proc_ms.p50) + 4}" y="14">p50 ${V.proc_ms.p50} ms</text>`;
    for (let t = 0; t <= mx; t += mx > 6 ? 2 : 1) s += `<text x="${px(t)}" y="${Hd - 6}" text-anchor="middle">${t}</text>`;
    $("perf").innerHTML = s + "</svg>";
    $("perfNote").textContent = `${V.frames} frames, ms per frame for grayscale → blur → diff → threshold → contours (decoding excluded). ` +
      `p50 ${V.proc_ms.p50} ms, p95 ${V.proc_ms.p95} ms, max ${V.proc_ms.max} ms.`;
  }

  // ---- background comparison -------------------------------------------
  const C = D.compare;
  const keys = Object.keys(C.frames);
  $("compare").innerHTML = keys.map((k) => ["first", "running"].map((m) =>
    `<figure><img loading="lazy" decoding="async" width="400" height="300" src="${C.frames[k][m].src}" alt="frame ${k}, ${m} background"><figcaption>frame ${k} · <b>${m}</b> background · ${C.frames[k][m].regions} boxes</figcaption></figure>`).join("")).join("");
  (() => {
    const n = C.first.regions.length, Wd = 1000, Hd = 140, mx = Math.max(...C.first.regions, ...C.running.regions) + 1;
    const line = (arr) => arr.map((v, i) => `${i ? "L" : "M"}${(Wd * i / n).toFixed(1)},${(Hd - 18 - (Hd - 30) * v / mx).toFixed(1)}`).join(" ");
    let s = `<svg viewBox="0 0 ${Wd} ${Hd}" width="100%" preserveAspectRatio="none" role="img" aria-label="Boxes per frame by background model">`;
    s += `<path d="${line(C.first.regions)}" fill="none" stroke="${DATA}" stroke-width="1.5" stroke-dasharray="5 3"/>`;
    s += `<path d="${line(C.running.regions)}" fill="none" stroke="${AMBER}" stroke-width="1.5"/>`;
    s += `</svg><p class="hint"><span style="color:${DATA}">dashed: first frame (mean ${C.first.mean} boxes)</span> · <span class="amber">solid: running average (mean ${C.running.mean} boxes)</span>, same pedestrian clip, every frame.</p>`;
    $("cmpChart").innerHTML = s;
  })();

  load("pedestrians"); renderEvents(); renderPerf();
})();
