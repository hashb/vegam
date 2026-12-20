/* Animated diagrams of the vegam documentation.
 *
 * A diagram is a <div class="vviz" data-viz="NAME"></div> in a page. The data
 * of the diagrams that show computations comes from vegam itself:
 * docs/viz/generate.py writes it to _static/viz-data/<dataset>.js at every
 * build, and this script loads it on the pages that need it. No dependencies.
 */
(function () {
  "use strict";

  const NS = "http://www.w3.org/2000/svg";
  const SCRIPT = document.currentScript ? document.currentScript.src : "";
  const DATA_ROOT = SCRIPT.replace(/viz\/vegam-viz\.js(\?.*)?$/, "viz-data/");
  const MEDIA_ROOT = SCRIPT.replace(/viz\/vegam-viz\.js(\?.*)?$/, "viz-media/");
  const REDUCED = !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  const loading = {};
  let uid = 0;

  // ------------------------------------------------------------------ utils

  function load(name) {
    window.VEGAM_VIZ_DATA = window.VEGAM_VIZ_DATA || {};
    if (window.VEGAM_VIZ_DATA[name]) return Promise.resolve(window.VEGAM_VIZ_DATA[name]);
    if (!loading[name]) {
      loading[name] = new Promise(function (resolve, reject) {
        const s = document.createElement("script");
        s.src = DATA_ROOT + name + ".js";
        s.onload = function () { resolve(window.VEGAM_VIZ_DATA[name]); };
        s.onerror = function () { reject(new Error("could not load " + s.src)); };
        document.head.appendChild(s);
      });
    }
    return loading[name];
  }

  function S(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    if (attrs) for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }

  function H(tag, cls, parent, html) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html != null) e.innerHTML = html;
    if (parent) parent.appendChild(e);
    return e;
  }

  function text(parent, x, y, str, cls, anchor) {
    const t = S("text", { x: x, y: y, class: cls || "lbl", "text-anchor": anchor || "start" }, parent);
    t.textContent = str;
    return t;
  }

  function ticks(d0, d1, n) {
    const step0 = (d1 - d0) / Math.max(1, n);
    const mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const e = step0 / mag;
    const step = (e >= 7.5 ? 10 : e >= 3.5 ? 5 : e >= 1.5 ? 2 : 1) * mag;
    const out = [];
    for (let v = Math.ceil(d0 / step - 1e-9) * step; v <= d1 + 1e-9 * step; v += step) out.push(+v.toFixed(10));
    return out;
  }

  function fmt(v) {
    return Math.abs(v) >= 100 ? v.toFixed(0) : String(+v.toFixed(3));
  }

  function lerp(a, b, f) { return a + (b - a) * f; }
  function lerpArr(a, b, f) {
    if (f <= 0) return a;
    if (f >= 1) return b;
    const out = new Array(a.length);
    for (let i = 0; i < a.length; i++) out[i] = a[i] == null || b[i] == null ? (f < 0.5 ? a[i] : b[i]) : a[i] + (b[i] - a[i]) * f;
    return out;
  }
  function ease(f) { return f < 0 ? 0 : f > 1 ? 1 : f * f * (3 - 2 * f); }
  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
  function max(a) { let m = -Infinity; for (const v of a) if (v != null && v > m) m = v; return m; }

  function nearest(xs, v) {
    let lo = 0, hi = xs.length - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (xs[mid] < v) lo = mid; else hi = mid;
    }
    return Math.abs(xs[lo] - v) <= Math.abs(xs[hi] - v) ? lo : hi;
  }

  function svgPoint(svg, ev) {
    const p = svg.createSVGPoint();
    p.x = ev.clientX;
    p.y = ev.clientY;
    return p.matrixTransform(svg.getScreenCTM().inverse());
  }

  // Convex polygon (list of [u, x]) clipped by the half-plane cu u + cx x <= rhs.
  function clip(poly, cu, cx, rhs) {
    const out = [];
    const f = function (p) { return cu * p[0] + cx * p[1] - rhs; };
    for (let i = 0; i < poly.length; i++) {
      const a = poly[i], b = poly[(i + 1) % poly.length];
      const fa = f(a), fb = f(b);
      if (fa <= 0) out.push(a);
      if ((fa < 0 && fb > 0) || (fa > 0 && fb < 0)) {
        const t = fa / (fa - fb);
        out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
      }
    }
    return out;
  }

  // ------------------------------------------------------------------- plot

  function Plot(svg, o) {
    this.svg = svg;
    this.x = o.x; this.y = o.y; this.w = o.w; this.h = o.h;
    this.xd = o.xd; this.yd = o.yd;
    this.g = S("g", {}, svg);
    const id = "vzclip" + ++uid;
    const cp = S("clipPath", { id: id }, S("defs", {}, this.g));
    S("rect", { x: o.x - 1, y: o.y - 3, width: o.w + 2, height: o.h + 6 }, cp);
    this.grid = S("g", {}, this.g);
    const yt = ticks(o.yd[0], o.yd[1], o.ny || 4);
    for (const v of yt) {
      S("line", { class: "gridline", x1: o.x, x2: o.x + o.w, y1: this.sy(v), y2: this.sy(v) }, this.grid);
      text(this.grid, o.x - 6, this.sy(v) + 4, (o.yfmt || fmt)(v), "tick", "end");
    }
    const xt = o.xticks || ticks(o.xd[0], o.xd[1], o.nx || 5);
    for (const v of xt) text(this.grid, this.sx(v), o.y + o.h + 15, fmt(v), "tick", "middle");
    S("line", { class: "ax", x1: o.x, x2: o.x + o.w, y1: o.y + o.h, y2: o.y + o.h }, this.grid);
    if (o.xlabel) text(this.grid, o.x + o.w, o.y + o.h + 31, o.xlabel, "axlabel", "end");
    if (o.ylabel) text(this.grid, o.x - 6, o.y - 10, o.ylabel, "axlabel", "start");
    this.layer = S("g", { "clip-path": "url(#" + id + ")" }, this.g);
    this.top = S("g", {}, this.g);
  }
  Plot.prototype.sx = function (v) { return this.x + ((v - this.xd[0]) / (this.xd[1] - this.xd[0])) * this.w; };
  Plot.prototype.sy = function (v) { return this.y + this.h - ((v - this.yd[0]) / (this.yd[1] - this.yd[0])) * this.h; };
  Plot.prototype.path = function (cls, parent) { return S("path", { class: cls }, parent || this.layer); };
  Plot.prototype.d = function (xs, ys) {
    let s = "", pen = false;
    for (let i = 0; i < xs.length; i++) {
      const y = ys[i];
      if (y == null || !isFinite(y) || xs[i] == null) { pen = false; continue; }
      s += (pen ? "L" : "M") + this.sx(xs[i]).toFixed(1) + "," + this.sy(y).toFixed(1);
      pen = true;
    }
    return s;
  };
  Plot.prototype.hline = function (v, cls) {
    return S("line", { class: cls || "limit", x1: this.x, x2: this.x + this.w, y1: this.sy(v), y2: this.sy(v) }, this.layer);
  };
  Plot.prototype.vline = function (v, cls, parent) {
    return S("line", { class: cls || "cursor", x1: this.sx(v), x2: this.sx(v), y1: this.y, y2: this.y + this.h }, parent || this.layer);
  };
  Plot.prototype.polyD = function (pts) {
    if (!pts.length) return "";
    return "M" + pts.map((p) => this.sx(p[0]).toFixed(1) + "," + this.sy(p[1]).toFixed(1)).join("L") + "Z";
  };

  // Hover readout: get() returns {xs, series: [{name, ys, dot}]}, values formatted by fmtv.
  function addHover(plot, get, xname, fmtv) {
    const g = S("g", { style: "display:none", "pointer-events": "none" }, plot.top);
    const line = S("line", { class: "cursor", y1: plot.y, y2: plot.y + plot.h }, g);
    const dots = [];
    const bg = S("rect", { class: "hover-bg", rx: 4 }, g);
    const tx = S("text", { class: "lbl2" }, g);
    const hit = S("rect", { class: "hit", x: plot.x, y: plot.y, width: plot.w, height: plot.h }, plot.top);
    fmtv = fmtv || function (v) { return v == null ? "–" : (+v).toFixed(3); };
    function show(ev) {
      const d = get();
      const p = svgPoint(plot.svg, ev);
      const xv = plot.xd[0] + ((p.x - plot.x) / plot.w) * (plot.xd[1] - plot.xd[0]);
      const i = nearest(d.xs, xv);
      const px = plot.sx(d.xs[i]);
      line.setAttribute("x1", px);
      line.setAttribute("x2", px);
      while (dots.length < d.series.length) dots.push(S("circle", { r: 4 }, g));
      const lines = [xname + " = " + fmtv(d.xs[i])];
      d.series.forEach(function (s, k) {
        const v = s.ys[i];
        dots[k].setAttribute("class", s.dot || "dotink");
        dots[k].style.display = v == null ? "none" : "";
        if (v != null) {
          dots[k].setAttribute("cx", px);
          dots[k].setAttribute("cy", clamp(plot.sy(v), plot.y, plot.y + plot.h));
        }
        lines.push(s.name + ": " + fmtv(v));
      });
      while (tx.firstChild) tx.removeChild(tx.firstChild);
      lines.forEach(function (l, k) {
        const ts = S("tspan", { x: 0, dy: k ? 14 : 0 }, tx);
        ts.textContent = l;
      });
      const right = px > plot.x + plot.w * 0.6;
      const bw = 8 + 6.2 * Math.max.apply(null, lines.map((l) => l.length));
      const bx = right ? px - bw - 10 : px + 10;
      const by = plot.y + 6;
      bg.setAttribute("x", bx);
      bg.setAttribute("y", by);
      bg.setAttribute("width", bw);
      bg.setAttribute("height", 8 + 14 * lines.length);
      tx.setAttribute("transform", "translate(" + (bx + 5) + "," + (by + 15) + ")");
      g.style.display = "";
    }
    hit.addEventListener("pointermove", show);
    hit.addEventListener("pointerdown", show);
    hit.addEventListener("pointerleave", function () { g.style.display = "none"; });
  }

  // ------------------------------------------------------------ the frame

  // The figure around a diagram: title, legend, SVG, controls and caption.
  function figure(root, o) {
    root.innerHTML = "";
    root.setAttribute("role", "figure");
    if (o.title) H("div", "vviz-title", root, o.title);
    if (o.legend) {
      const lg = H("div", "vviz-legend", root);
      o.legend.forEach(function (it) {
        const sp = H("span", it.style || "", lg);
        sp.style.setProperty("--sw", it.color);
        sp.textContent = it.label;
      });
    }
    const svg = S("svg", { viewBox: "0 0 " + o.w + " " + o.h, role: "img", "aria-label": o.title || "" }, root);
    const controls = H("div", "vviz-controls", root);
    const caption = H("div", "vviz-caption", root);
    caption.setAttribute("aria-live", "polite");
    return { svg: svg, controls: controls, caption: caption };
  }

  // A timeline: plays `render(pos)` for pos in [0, total], holding at the end, in a loop.
  function player(root, f, total, render, o) {
    o = o || {};
    const btn = H("button", "", f.controls, "Play");
    btn.type = "button";
    const range = H("input", "", f.controls);
    range.type = "range";
    range.min = 0;
    range.max = 1000;
    range.value = 0;
    range.setAttribute("aria-label", o.rangeLabel || "Position in the animation");
    const speed = o.speed || 1;
    const hold = o.hold == null ? 1.5 : o.hold;
    let clock = o.start || 0, playing = false, last = null, visible = false, userPaused = false;
    function draw() {
      const pos = clamp(clock, 0, total);
      range.value = Math.round((pos / total) * 1000);
      render(pos);
    }
    function frame(ts) {
      if (!playing) return;
      if (last != null) {
        clock += ((ts - last) / 1000) * speed;
        if (clock > total + hold) clock = 0;
        draw();
      }
      last = ts;
      requestAnimationFrame(frame);
    }
    function play() {
      if (playing) return;
      if (clock >= total) clock = 0;
      playing = true;
      last = null;
      btn.textContent = "Pause";
      requestAnimationFrame(frame);
    }
    function pause() {
      playing = false;
      btn.textContent = "Play";
    }
    btn.addEventListener("click", function () {
      if (playing) { pause(); userPaused = true; } else { userPaused = false; play(); }
    });
    range.addEventListener("input", function () {
      pause();
      userPaused = true;
      clock = (range.value / 1000) * total;
      draw();
    });
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (entries) {
        visible = entries[0].isIntersecting;
        if (visible && !userPaused && !REDUCED) play();
        else if (!visible) pause();
      }, { threshold: 0.35 }).observe(root);
    }
    if (REDUCED && o.reducedPos != null) clock = o.reducedPos;
    draw();
  }

  // ---------------------------------------------------------------- diagrams

  const VIZ = {};

  // The pipeline of vegam, step by step.
  VIZ.pipeline = function (root) {
    const steps = [
      ["Path", "q(s), s in [0, 1]", "Geometric path q(s) in joint space as a function of path position s."],
      ["Gridpoints", "s0 < s1 < ... < sN", "Discretize the path into grid intervals. TOPPRA3 proposes geometry-aware gridpoints (15 per segment by default, denser at short blends and endpoints)."],
      ["Stage rows", "constraints in (u, x)", "Evaluate each canonical constraint at the gridpoints and compile per-stage linear inequalities in path acceleration u = s̈ and squared path velocity x = ṡ²."],
      ["Backward pass", "controllable sets", "Propagate controllable sets Kᵢ backward from x_N = 0 via one allocation-free 2D LP per stage."],
      ["Forward pass", "greedy integration", "Integrate forward from x_0 = 0, choosing the maximum admissible uᵢ with x_{i+1} ∈ K_{i+1} to obtain the time-optimal second-order profile (TOPP-RA)."],
      ["Jerk refinement", "TOPPRA3: SLP", "When third-order constraints are present, TOPPRA3 jointly optimizes (x_k, a_k) at gridpoints via banded sequential linear programming."],
      ["Limit enforcement", "sampled verification", "Sample the continuous output trajectory between gridpoints; detected violations trigger local tightening, collocation insertion, grid refinement, or uniform slowdown."],
      ["Trajectory", "q(t) within limits", "Return a path-exact Parameterizer satisfying the checked limits: ConstAccel for TOPPRA, QuinticSpline for TOPPRA3."],
    ];
    const f = figure(root, { title: "From a path to a trajectory", w: 720, h: 260 });
    const svg = f.svg;
    const bw = 152, bh = 74, gap = 31, x0 = 9;
    const pos = steps.map(function (_, i) {
      const row = i < 4 ? 0 : 1;
      const col = row === 0 ? i : 7 - i;
      return [x0 + col * (bw + gap), row === 0 ? 14 : 160];
    });
    const defs = S("defs", {}, svg);
    const mk = S("marker", { id: "vzarrow" + ++uid, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, defs);
    S("path", { d: "M0,0L10,5L0,10z", fill: "context-stroke" }, mk);
    const marker = "url(#" + mk.id + ")";
    const arrows = [];
    function arrow(d, extra) {
      const a = S("path", { d: d, class: "arrow", "marker-end": marker }, svg);
      if (extra) a.setAttribute("stroke-dasharray", extra);
      arrows.push(a);
      return a;
    }
    for (let i = 0; i < 7; i++) {
      const a = pos[i], b = pos[i + 1];
      if (i === 3) arrow("M" + (a[0] + bw / 2) + "," + (a[1] + bh + 2) + "V" + (b[1] - 3));
      else if (i < 3) arrow("M" + (a[0] + bw + 2) + "," + (a[1] + bh / 2) + "H" + (b[0] - 3));
      else arrow("M" + (a[0] - 2) + "," + (a[1] + bh / 2) + "H" + (b[0] + bw + 3));
    }
    const lp = pos[6], tp = pos[2];
    const loop = arrow("M" + (lp[0] + bw * 0.7) + "," + (lp[1] - 2) + "C" + (lp[0] + bw * 0.7) + "," + (lp[1] - 40) + " " + (tp[0] + bw * 0.3) + "," + (tp[1] + bh + 40) + " " + (tp[0] + bw * 0.3) + "," + (tp[1] + bh + 3), "5 4");
    const loopLabel = text(svg, tp[0] + bw * 0.3 + 14, 128, "tighten or refine, re-solve", "lbl2", "start");
    const boxes = steps.map(function (st, i) {
      const g = S("g", {}, svg);
      const r = S("rect", { x: pos[i][0], y: pos[i][1], width: bw, height: bh, class: "box" + (i === 5 ? " opt" : "") }, g);
      text(g, pos[i][0] + bw / 2, pos[i][1] + 30, st[0], "lbl", "middle").setAttribute("font-weight", "600");
      text(g, pos[i][0] + bw / 2, pos[i][1] + 50, st[1], "lbl2", "middle");
      return r;
    });
    player(root, f, steps.length * 2.6 - 0.01, function (p) {
      const k = Math.floor(p / 2.6);
      boxes.forEach(function (b, i) { b.setAttribute("class", "box" + (i === 5 ? " opt" : "") + (i === k ? " on" : "")); });
      arrows.forEach(function (a, i) { a.setAttribute("class", "arrow" + (i === k - 1 ? " on" : "")); });
      loop.setAttribute("class", "arrow" + (k === 6 ? " on" : ""));
      loopLabel.setAttribute("class", k === 6 ? "lbl" : "lbl2");
      f.caption.innerHTML = "<b>" + (k + 1) + ". " + steps[k][0] + ".</b> " + steps[k][2];
    }, { hold: 0, reducedPos: 0 });
  };

  // A simulation video with plots that follow it. The videos run at D.slow of
  // real time, so the simulated time is video.currentTime * D.slow. `sources`
  // are played in turn; render(t, k) draws the plots of source k at time t.
  function videoPlayer(root, f, o) {
    const box = H("div", "vviz-video", null);
    f.svg.parentNode.insertBefore(box, f.svg);
    const video = H("video", "", box);
    video.muted = true;
    video.playsInline = true;
    video.preload = o.preload || "auto";
    video.setAttribute("aria-label", o.label || "Simulation video");
    video.style.aspectRatio = o.aspect || "32 / 9";
    if (o.maxWidth) video.style.maxWidth = o.maxWidth;
    let k = 0, playing = false, userPaused = false;
    const btn = H("button", "", f.controls, "Play");
    btn.type = "button";
    const tabs = (o.tabs || []).map(function (name, i) {
      const b = H("button", "tab", f.controls, name);
      b.type = "button";
      b.addEventListener("click", function () { userPaused = true; select(i, true); pause(); });
      return b;
    });
    const range = H("input", "", f.controls);
    range.type = "range";
    range.min = 0;
    range.max = 1000;
    range.value = 0;
    range.setAttribute("aria-label", o.rangeLabel || "Time");
    function draw() {
      const d = video.duration || 1;
      range.value = Math.round((video.currentTime / d) * 1000);
      o.render(video.currentTime * o.slow, k);
    }
    function select(i, keep) {
      k = i;
      tabs.forEach(function (b, j) { b.classList.toggle("on", j === i); b.setAttribute("aria-pressed", j === i ? "true" : "false"); });
      const src = MEDIA_ROOT + o.sources[i];
      if (video.getAttribute("src") !== src) video.setAttribute("src", src);
      else if (!keep) video.currentTime = 0;
      draw();
    }
    function loop() {
      if (!playing) return;
      draw();
      requestAnimationFrame(loop);
    }
    function play() {
      if (playing) return;
      playing = true;
      btn.textContent = "Pause";
      const p = video.play();
      if (p && p.catch) p.catch(function () { pause(); });
      requestAnimationFrame(loop);
    }
    function pause() {
      playing = false;
      btn.textContent = "Play";
      video.pause();
      draw();
    }
    video.addEventListener("ended", function () {
      if (!playing) return;
      setTimeout(function () {
        if (!playing) return;
        select((k + 1) % o.sources.length);
        video.play();
      }, 700);
    });
    video.addEventListener("loadeddata", draw);
    video.addEventListener("seeked", draw);
    btn.addEventListener("click", function () {
      if (playing) { pause(); userPaused = true; } else { userPaused = false; play(); }
    });
    range.addEventListener("input", function () {
      if (playing) { pause(); userPaused = true; }
      if (video.duration) video.currentTime = (range.value / 1000) * video.duration;
      draw();
    });
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (entries) {
        if (entries[0].isIntersecting && !userPaused && !REDUCED) play();
        else if (!entries[0].isIntersecting && playing) pause();
      }, { threshold: 0.35 }).observe(root);
    }
    select(0);
  }

  // Interpolates d[key] at time t of the samples d.t.
  function sampleAt(d, key, t) {
    const xs = d.t, ys = d[key];
    if (t <= xs[0]) return ys[0];
    if (t >= xs[xs.length - 1]) return ys[ys.length - 1];
    let lo = 0, hi = xs.length - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xs[m] <= t) lo = m; else hi = m; }
    return lerp(ys[lo], ys[hi], (t - xs[lo]) / (xs[hi] - xs[lo]));
  }

  // Moves a cursor line and one dot per run to time t on a plot. The videos
  // run on after the last sample (split_screen holds the final frame so the
  // results can be read), so the cursor stops at the right edge of the plot.
  function follow(plot, runs, key) {
    const line = plot.vline(0, "cursor", plot.top);
    const dots = runs.map((r) => S("circle", { class: r.dot, r: 5 }, plot.top));
    return function (t) {
      t = clamp(t, plot.xd[0], plot.xd[1]);
      line.setAttribute("x1", plot.sx(t)); line.setAttribute("x2", plot.sx(t));
      runs.forEach(function (r, i) {
        const tt = Math.min(t, r.d.t[r.d.t.length - 1]);
        dots[i].setAttribute("cx", plot.sx(tt));
        dots[i].setAttribute("cy", clamp(plot.sy(sampleAt(r.d, key, tt)), plot.y, plot.y + plot.h));
      });
    };
  }

  function extent(arrays, pad) {
    let lo = Infinity, hi = -Infinity;
    arrays.forEach(function (a) { for (const v of a) { if (v < lo) lo = v; if (v > hi) hi = v; } });
    const m = (hi - lo || Math.max(Math.abs(lo), 1)) * (pad == null ? 0.08 : pad);
    return [lo - m, hi + m];
  }

  // A small time plot of `key` for each run, with a hover readout and a cursor.
  function timePlot(svg, runs, key, o) {
    const T = Math.max.apply(null, runs.map((r) => r.d.t[r.d.t.length - 1]));
    const yd = o.yd || extent(runs.map((r) => r.d[key]).concat(o.lines ? [o.lines] : []));
    const p = new Plot(svg, { x: o.x, y: o.y, w: o.w, h: o.h, xd: [0, T], yd: yd, ylabel: o.ylabel, xlabel: o.xlabel || "time (s)", ny: o.ny || 3, nx: o.nx || 4 });
    (o.lines || []).forEach((v) => p.hline(v));
    runs.forEach((r) => p.path(r.cls).setAttribute("d", p.d(r.d.t, r.d[key])));
    const xs = runs.reduce((a, r) => (r.d.t.length > a.length ? r.d.t : a), []);
    const hover = { xs: xs, series: runs.map((r) => ({ name: r.name, ys: xs.map((t) => sampleAt(r.d, key, t)), dot: r.dot })) };
    addHover(p, function () { return hover; }, "t", o.fmt);
    return follow(p, runs, key);
  }

  // The UR5e simulated in MuJoCo, timed by TOPPRA and by TOPPRA3.
  VIZ.ur5e = function (root, D) {
    const runs = [
      { name: "TOPPRA", d: D.toppra, cls: "s2", dot: "dot2" },
      { name: "TOPPRA3", d: D.toppra3, cls: "s1", dot: "dot1" },
    ];
    const f = figure(root, {
      title: "A UR5e in MuJoCo, timed by TOPPRA (acceleration limits) and TOPPRA3 (and jerk limits)",
      w: 720, h: 200,
      legend: [
        { label: "TOPPRA (" + D.toppra.duration.toFixed(2) + " s)", color: "var(--vz-s2)" },
        { label: "TOPPRA3 (" + D.toppra3.duration.toFixed(2) + " s)", color: "var(--vz-s1)" },
        { label: "limit", color: "var(--vz-ink2)", style: "dash" },
      ],
    });
    const J = D.joint + 1;
    const fs = [
      timePlot(f.svg, runs, "s", { x: 40, y: 22, w: 180, h: 125, yd: [0, 1], ylabel: "path position s", ny: 2 }),
      timePlot(f.svg, runs, "qdd", { x: 280, y: 22, w: 180, h: 125, lines: [D.alim, -D.alim], yd: [-D.alim * 1.25, D.alim * 1.25], ylabel: "joint " + J + " acceleration (rad/s²)", fmt: (v) => (+v).toFixed(1) }),
      timePlot(f.svg, runs, "tau", { x: 520, y: 22, w: 190, h: 125, ylabel: "joint " + J + " motor torque (N m)", fmt: (v) => (+v).toFixed(1) }),
    ];
    videoPlayer(root, f, {
      slow: D.slow, sources: [D.video], label: "Simulation of the UR5e, TOPPRA on the left, TOPPRA3 on the right",
      render: function (t) {
        fs.forEach((fn) => fn(t));
        f.caption.innerHTML = "<b>t = " + t.toFixed(2) + " s, half speed.</b> Joint " + J + " (shoulder) accelerates in bang-bang jumps with TOPPRA. TOPPRA3 bounds the jerk, so acceleration and torque ramp, and the motion takes " +
          (100 * (D.toppra3.duration / D.toppra.duration - 1)).toFixed(0) + "% longer. The torques come from the simulation, with a 5 kg payload.";
      },
    });
  };

  // The torque limits of JointTorque on a UR5e with weak motors, in MuJoCo.
  VIZ.torque = function (root, D) {
    const runs = [
      { name: "without", d: D.without, cls: "s2", dot: "dot2" },
      { name: "with JointTorque", d: D.with, cls: "s1", dot: "dot1" },
    ];
    const L = D.torque_limit, J = D.joint + 1;
    const f = figure(root, {
      title: "Torque limits on a UR5e in MuJoCo: motors at " + Math.round(100 * D.fraction) + "% of their rated torque, 5 kg payload",
      w: 720, h: 200,
      legend: [
        { label: "without torque limits (" + D.without.duration.toFixed(2) + " s)", color: "var(--vz-s2)" },
        { label: "with JointTorque (" + D.with.duration.toFixed(2) + " s)", color: "var(--vz-s1)" },
        { label: "motor limit", color: "var(--vz-ink2)", style: "dash" },
      ],
    });
    const fs = [
      timePlot(f.svg, runs, "need", { x: 46, y: 22, w: 300, h: 125, lines: [L, -L], ylabel: "joint " + J + " torque the trajectory needs (N m)", fmt: (v) => (+v).toFixed(1) }),
      timePlot(f.svg, runs, "error", { x: 410, y: 22, w: 300, h: 125, yd: [0, 1.1 * Math.max(D.without.max_error, 1)], ylabel: "distance of the tool from the path (mm)", fmt: (v) => (+v).toFixed(1) }),
    ];
    videoPlayer(root, f, {
      slow: D.slow, sources: [D.video], label: "Simulation of the UR5e, without torque limits on the left, with JointTorque on the right",
      render: function (t) {
        fs.forEach((fn) => fn(t));
        f.caption.innerHTML = "<b>t = " + t.toFixed(2) + " s, half speed.</b> Planned with velocity and acceleration limits alone, joint " + J + " demands more torque than its motor can deliver (left): in simulation the motors saturate " +
          Math.round(100 * D.without.saturated) + "% of the time and the tool drifts up to " + D.without.max_error.toFixed(0) + " mm off the path. Adding <code>JointTorque</code> keeps commands inside motor limits and holds tracking within " +
          D.with.max_error.toFixed(1) + " mm, adding only " + Math.round(100 * (D.with.duration / D.without.duration - 1)) + "% to duration.";
      },
    });
  };

  VIZ.example = function (root, D) {
    const cases = D.cases, first = cases[0], count = first.plots.length;
    const colors = ["var(--vz-s2)", "var(--vz-s1)"];
    const f = figure(root, {
      title: cases.length > 1 ? "Compare the two timings" : first.label,
      w: 720, h: 169,
      legend: first.runs.map((run, i) => ({ label: run.label, color: colors[i] })),
    });
    const panels = cases.map(function (item) {
      const group = S("g", {}, f.svg);
      const runs = item.runs.map((d, i) => ({ d: d, name: d.label, cls: i ? "s1" : "s2", dot: i ? "dot1" : "dot2" }));
      const width = 720 / count;
      const plots = item.plots.map(([key, title, threshold], i) => timePlot(group, runs, key, {
        x: 44 + width * i, y: 23, w: width - 54, h: 105, ylabel: title, nx: count === 1 ? 6 : 3,
        lines: threshold == null ? [] : [threshold],
      }));
      return { group: group, plots: plots };
    });
    let selected = -1;
    videoPlayer(root, f, {
      slow: D.slow, sources: cases.map((item) => item.video), preload: "metadata",
      tabs: cases.length > 1 ? cases.map((item) => item.label) : [],
      aspect: first.runs.length === 1 ? "16 / 9" : "32 / 9",
      maxWidth: first.runs.length === 1 ? "560px" : null,
      label: "MuJoCo UR5e simulation: " + first.runs.map((run) => run.label).join(" compared with "),
      render: function (t, k) {
        if (selected !== k) {
          selected = k;
          panels.forEach((panel, i) => { panel.group.style.display = i === k ? "" : "none"; });
          f.caption.textContent = cases[k].runs.map((run) => run.label + " · " + run.result + " · " +
            run.duration.toFixed(2) + " s move").join("\n") + "\nPlayback is at half speed.";
        }
        panels[k].plots.forEach((render) => render(t));
      },
    });
  };

  // Rows of a stage: [cu, cx, rhs, kind, joint, end].
  function uRange(rows, x) {
    let lo = -Infinity, hi = Infinity;
    for (const r of rows) {
      const rhs = r[2] - r[1] * x;
      if (Math.abs(r[0]) < 1e-12) { if (rhs < -1e-9) return null; continue; }
      const v = rhs / r[0];
      if (r[0] > 0) hi = Math.min(hi, v); else lo = Math.max(lo, v);
    }
    return lo <= hi ? [lo, hi] : null;
  }

  // TOPP-RA in the phase plane: feasible sets, backward pass, forward pass.
  VIZ.phase = function (root, D) {
    const g = D.gridpoints, N = g.length - 1, K = D.controllable, F = D.feasible;
    const ymax = 1.18 * Math.max(max(K.map((k) => k[1])), max(D.x));
    const f = figure(root, {
      title: "TOPP-RA in the phase plane (squared path velocity x = ṡ² along the path)",
      w: 720, h: 320,
      legend: [
        { label: "feasible at each gridpoint", color: "var(--vz-fill2)", style: "box" },
        { label: "controllable set", color: "var(--vz-s1)", style: "box" },
        { label: "reachable from the current x", color: "var(--vz-s2)" },
        { label: "profile x(s)", color: "var(--vz-ink)" },
        { label: "maximum velocity curve (MVC)", color: "var(--vz-ink2)", style: "dash" },
      ],
    });
    const p = new Plot(f.svg, { x: 58, y: 22, w: 650, h: 255, xd: [-0.01, 1.01], yd: [0, ymax], xlabel: "path position s", ylabel: "x = ṡ²", nx: 10, ny: 4 });
    p.path("limit").setAttribute("d", p.d(D.mvc.s, D.mvc.x));
    const bw = Math.max(3, (p.w / N) * 0.42);
    const feas = [], ctrl = [];
    for (let i = 0; i <= N; i++) {
      const hi = F[i][1] == null ? ymax * 2 : F[i][1];
      feas.push(S("rect", { class: "bar-feasible", x: p.sx(g[i]) - bw / 2, width: bw, y: p.sy(Math.min(hi, ymax * 1.05)), height: p.sy(F[i][0]) - p.sy(Math.min(hi, ymax * 1.05)) }, p.layer));
      ctrl.push(S("rect", { class: "bar-ctrl", x: p.sx(g[i]) - bw / 2, width: bw, y: p.sy(K[i][1]), height: Math.max(1, p.sy(K[i][0]) - p.sy(K[i][1])) }, p.layer));
    }
    const prof = p.path("s1");
    prof.setAttribute("class", "");
    prof.setAttribute("style", "stroke: var(--vz-ink); stroke-width: 2; fill: none");
    const reach = S("line", { class: "reach" }, p.layer);
    const dot = S("circle", { class: "dotink", r: 4.5 }, p.top);
    const stageMark = S("rect", { class: "crit-fill", y: p.y, height: p.h, style: "fill: var(--vz-s1-soft)" }, p.layer);
    p.layer.insertBefore(stageMark, p.layer.firstChild.nextSibling);
    const A = 1.5, B = A + N + 1, C = B + N, total = C + 0.01;
    player(root, f, total, function (t) {
      const fa = clamp(t / A, 0, 1);
      feas.forEach((r) => r.setAttribute("opacity", ease(fa)));
      const nb = t < A ? 0 : Math.min(N + 1, Math.floor(t - A) + 1);
      ctrl.forEach(function (r, i) { r.style.display = i >= N + 1 - nb ? "" : "none"; });
      reach.style.display = "none";
      stageMark.style.display = "none";
      if (t < A) {
        prof.setAttribute("d", "");
        dot.style.display = "none";
        f.caption.innerHTML = "<b>Feasible sets.</b> At each of the " + (N + 1) + " gridpoints, local velocity and acceleration constraints bound squared path velocity up to the maximum velocity curve (dashed).";
      } else if (t < B) {
        const i = N + 1 - nb;
        prof.setAttribute("d", "");
        dot.style.display = "none";
        stageMark.style.display = "";
        stageMark.setAttribute("x", p.sx(g[Math.max(i, 0)]) - bw);
        stageMark.setAttribute("width", (i < N ? p.sx(g[i + 1]) - p.sx(g[i]) : 0) + 2 * bw);
        f.caption.innerHTML = i === N
          ? "<b>Backward pass.</b> The motion ends at rest: the controllable set of the last gridpoint is x = 0."
          : "<b>Backward pass, stage " + i + ".</b> Keep the velocities at s = " + g[i].toFixed(3) + " from which some admissible path acceleration reaches the controllable set of the next gridpoint: a 2D linear program (see the next diagram).";
      } else {
        const k = Math.min(N, Math.floor(t - B) + 1);
        const fr = clamp(t - B - (k - 1), 0, 1);
        const xs = g.slice(0, k), ys = D.x.slice(0, k);
        const i = k - 1;
        if (i < N) {
          const rows = D.stages[i];
          const ur = uRange(rows, D.x[i]);
          const dl = g[i + 1] - g[i];
          if (ur) {
            const lo = Math.max(D.x[i] + 2 * dl * ur[0], 0), hi = D.x[i] + 2 * dl * ur[1];
            reach.style.display = "";
            reach.setAttribute("x1", p.sx(g[i + 1])); reach.setAttribute("x2", p.sx(g[i + 1]));
            reach.setAttribute("y1", p.sy(lo)); reach.setAttribute("y2", p.sy(Math.min(hi, ymax * 1.05)));
          }
          if (fr > 0.5) { xs.push(lerp(g[i], g[i + 1], ease((fr - 0.5) * 2))); ys.push(lerp(D.x[i], D.x[i + 1], ease((fr - 0.5) * 2))); }
          f.caption.innerHTML = "<b>Forward pass, stage " + i + ".</b> From x = " + D.x[i].toFixed(3) + ", the admissible accelerations reach the orange interval at the next gridpoint; take its highest point inside the controllable set.";
        } else {
          xs.push(g[N]); ys.push(D.x[N]);
          f.caption.innerHTML = "<b>Done.</b> The forward pass gives the time-optimal profile on this grid (" + D.duration.toFixed(2) + " s): it never leaves the controllable sets, so it never has to brake harder than the limits allow.";
        }
        prof.setAttribute("d", p.d(xs, ys));
        dot.style.display = "";
        dot.setAttribute("cx", p.sx(xs[xs.length - 1])); dot.setAttribute("cy", p.sy(ys[ys.length - 1]));
      }
    }, { speed: 4, start: A, reducedPos: total, rangeLabel: "Step of the algorithm" });
  };

  // The 2D linear program of one stage of the backward pass.
  VIZ.stage = function (root, D) {
    const g = D.gridpoints, N = g.length - 1, K = D.controllable;
    const BIG = 1e4;
    const box = [[-BIG, -1], [BIG, -1], [BIG, BIG], [-BIG, BIG]];
    function polyOf(rows) {
      let P = box;
      for (const r of rows) P = clip(P, r[0], r[1], r[2]);
      return P;
    }
    // Domain shared by all stages.
    let umax = 0, xmax = 0;
    D.stages.forEach(function (rows) {
      polyOf(rows).forEach(function (v) { umax = Math.max(umax, Math.abs(v[0])); xmax = Math.max(xmax, v[1]); });
    });
    xmax = Math.min(xmax, 1.6 * max(K.map((k) => k[1])));
    umax = Math.min(umax, 12);
    const f = figure(root, {
      title: "One stage of the backward pass: a linear program in (u, x)",
      w: 720, h: 320,
      legend: [
        { label: "admissible (u, x) so far", color: "var(--vz-s1)", style: "box" },
        { label: "reaches the next controllable set", color: "var(--vz-s2)", style: "box" },
        { label: "newest rows", color: "var(--vz-s2)" },
        { label: "controllable set Kᵢ (range of x)", color: "var(--vz-ink)" },
      ],
    });
    const p = new Plot(f.svg, { x: 58, y: 22, w: 520, h: 255, xd: [-umax, umax], yd: [0, xmax * 1.05], xlabel: "path acceleration u = s̈", ylabel: "x = ṡ²", nx: 6, ny: 4 });
    const lines = S("g", {}, p.layer);
    const target = p.path("poly-target");
    const poly = p.path("poly");
    const kseg = S("line", { style: "stroke: var(--vz-ink); stroke-width: 5; stroke-linecap: round" }, p.top);
    const info = S("g", {}, f.svg);
    const infoText = [0, 1, 2, 3, 4].map((k) => text(info, 596, 50 + k * 20, "", k ? "lbl2" : "lbl"));
    function lineD(r) {
      const u0 = -umax * 1.2, u1 = umax * 1.2, x0 = -0.1 * xmax, x1 = xmax * 1.2;
      let a, b;
      if (Math.abs(r[1]) * (u1 - u0) > Math.abs(r[0]) * (x1 - x0)) {
        a = [u0, (r[2] - r[0] * u0) / r[1]]; b = [u1, (r[2] - r[0] * u1) / r[1]];
      } else {
        a = [(r[2] - r[1] * x0) / r[0], x0]; b = [(r[2] - r[1] * x1) / r[0], x1];
      }
      return "M" + p.sx(a[0]) + "," + p.sy(a[1]) + "L" + p.sx(b[0]) + "," + p.sy(b[1]);
    }
    const STEPS = 4, per = 1.4;
    const total = N * STEPS * per - 0.01;
    let lastKey = "";
    player(root, f, total, function (t) {
      const k = Math.floor(t / (STEPS * per));
      const i = N - 1 - k;
      const step = Math.min(STEPS - 1, Math.floor((t - k * STEPS * per) / per));
      const key = i + ":" + step;
      if (key === lastKey) return;
      lastKey = key;
      const rows = D.stages[i];
      const dl = g[i + 1] - g[i];
      const tRows = [[2 * dl, 1, K[i + 1][1]], [-2 * dl, -1, -K[i + 1][0]]];
      const shown = rows.filter((r) => r[3] === 0 || step >= 1);
      while (lines.firstChild) lines.removeChild(lines.firstChild);
      shown.forEach(function (r) {
        const isNew = (step === 0 && r[3] === 0) || (step === 1 && r[3] === 1);
        S("path", { class: "halfplane" + (isNew ? " new" : ""), d: lineD(r) }, lines);
      });
      if (step >= 2) tRows.forEach((r) => S("path", { class: "halfplane" + (step === 2 ? " new" : ""), d: lineD(r) }, lines));
      const P = polyOf(shown);
      poly.setAttribute("d", p.polyD(step >= 2 ? polyOf(shown.concat(tRows)) : P));
      let band = box;
      tRows.forEach((r) => { band = clip(band, r[0], r[1], r[2]); });
      target.setAttribute("d", step >= 2 ? p.polyD(band) : "");
      target.style.opacity = step >= 2 ? 1 : 0;
      if (step === 3) {
        const Q = polyOf(shown.concat(tRows));
        const xs = Q.map((v) => v[1]);
        const lo = Math.min.apply(null, xs), hi = Math.max.apply(null, xs);
        kseg.style.display = "";
        kseg.setAttribute("x1", p.x + 3); kseg.setAttribute("x2", p.x + 3);
        kseg.setAttribute("y1", p.sy(lo)); kseg.setAttribute("y2", p.sy(hi));
      } else kseg.style.display = "none";
      infoText[0].textContent = "Stage i = " + i + " of " + N;
      infoText[1].textContent = "s = " + g[i].toFixed(3) + ",  Δ = " + dl.toFixed(4);
      infoText[2].textContent = shown.length + (step >= 2 ? 2 : 0) + " of " + (rows.length + 2) + " rows";
      infoText[3].textContent = "Kᵢ₊₁ = [" + K[i + 1][0].toFixed(3) + ", " + K[i + 1][1].toFixed(3) + "]";
      infoText[4].textContent = step === 3 ? "Kᵢ = [" + K[i][0].toFixed(3) + ", " + K[i][1].toFixed(3) + "]" : "";
      const capt = [
        "<b>Limits at s<sub>i</sub>.</b> Each joint's acceleration limit is a pair of rows a u + b x ≤ c; each velocity limit bounds x. The admissible set is their intersection.",
        "<b>Limits at s<sub>i+1</sub>.</b> TOPP-RA's interpolation discretization also requires the limits at the next gridpoint, with x + 2Δu in place of x.",
        "<b>Reach the next set.</b> Keep only the (u, x) whose next velocity x + 2Δu lies in K<sub>i+1</sub>.",
        "<b>Controllable set.</b> The lowest and highest x of what remains form K<sub>i</sub>: two linear programs, solved by vegam's allocation-free 2D solver (LP2D).",
      ];
      f.caption.innerHTML = capt[step];
    }, { speed: 1, hold: 0, start: 9 * STEPS * per, reducedPos: 9 * STEPS * per + STEPS * per - 0.1, rangeLabel: "Stage and step" });
  };

  // The SLP iterations of TOPPRA3.
  VIZ.refine = function (root, D) {
    const g = D.gridpoints, F = D.frames;
    const ymax = 1.12 * Math.max.apply(null, F.map((fr) => max(fr.sd)));
    const jmax = Math.max(1.6, Math.min(4, 1.1 * Math.max.apply(null, F.map((fr) => fr.max_jerk))));
    const f = figure(root, {
      title: "TOPPRA3: from the TOPP-RA warm start to a jerk-limited profile",
      w: 720, h: 380,
      legend: [
        { label: "joint 1", color: "var(--vz-s1)" },
        { label: "joint 2", color: "var(--vz-s2)" },
        { label: "joint 3", color: "var(--vz-s3)" },
        { label: "current iterate", color: "var(--vz-ink)" },
        { label: "TOPP-RA warm start", color: "var(--vz-ink2)" },
        { label: "limit", color: "var(--vz-ink2)", style: "dash" },
      ],
    });
    const p1 = new Plot(f.svg, { x: 58, y: 22, w: 650, h: 120, xd: [0, 1], yd: [0, ymax], ylabel: "path velocity ṡ at the gridpoints", xlabel: "path position s", ny: 3, nx: 10 });
    p1.path("faint").setAttribute("d", p1.d(g, F[0].sd));
    const sdLine = p1.path("s3");
    sdLine.setAttribute("style", "stroke: var(--vz-ink)");
    const p2 = new Plot(f.svg, { x: 58, y: 200, w: 650, h: 135, xd: [0, 1], yd: [-jmax, jmax], ylabel: "joint jerk / jerk limit", xlabel: "normalized time t / T", ny: 4, nx: 10 });
    S("rect", { class: "crit-fill", x: p2.x, width: p2.w, y: p2.sy(jmax), height: p2.sy(1) - p2.sy(jmax) }, p2.layer);
    S("rect", { class: "crit-fill", x: p2.x, width: p2.w, y: p2.sy(-1), height: p2.sy(-jmax) - p2.sy(-1) }, p2.layer);
    p2.hline(1); p2.hline(-1);
    const jl = [p2.path("s1"), p2.path("s2"), p2.path("s3")];
    let cur = { u: F[0].u, j: F[0].jerk };
    addHover(p2, function () {
      return { xs: cur.u, series: cur.j.map((ys, i) => ({ name: "joint " + (i + 1), ys: ys, dot: ["dot1", "dot2", "dot3"][i] })) };
    }, "t/T");
    const per = 1.6;
    const total = (F.length - 1) * per + 0.01;
    player(root, f, total, function (t) {
      const k = Math.min(F.length - 1, Math.floor(t / per));
      const fr = k >= F.length - 1 ? 0 : ease(((t - k * per) / per - 0.55) / 0.45);
      const a = F[k], b = F[Math.min(k + 1, F.length - 1)];
      const sd = lerpArr(a.sd, b.sd, fr);
      const jj = a.jerk.map((j, i) => lerpArr(j, b.jerk[i], fr));
      cur = { u: a.u, j: jj };
      sdLine.setAttribute("d", p1.d(g, sd));
      jl.forEach((l, i) => l.setAttribute("d", p2.d(a.u, jj[i])));
      const show = fr > 0.5 ? b : a;
      f.caption.innerHTML = "<b>" + show.label + ".</b> Duration " + show.duration.toFixed(3) + " s, largest jerk " + show.max_jerk.toFixed(2) + "× the limit. " +
        (show === F[0]
          ? "The second-order profile jumps in acceleration: its jerk exceeds the limits (red bands)."
          : "Each iteration solves a banded linear program over the velocities and accelerations of all gridpoints, with the third-order limits linearized in a trust region.");
    }, { reducedPos: total, rangeLabel: "Iteration" });
  };

  // The limit enforcement on the continuous output.
  VIZ.enforcement = function (root, D) {
    const F = D.frames, g = D.gridpoints;
    const ymax = Math.max(1.2, 1.05 * Math.max.apply(null, F.map((fr) => max(fr.a))));
    const f = figure(root, {
      title: "Limit enforcement: checking the continuous output, not only the gridpoints",
      w: 720, h: 300,
      legend: [
        { label: "acceleration / limit (largest joint)", color: "var(--vz-s1)" },
        { label: "velocity / limit", color: "var(--vz-s3)" },
        { label: "above the limit", color: "var(--vz-crit)" },
        { label: "gridpoints", color: "var(--vz-ink2)", style: "dash" },
      ],
    });
    const p = new Plot(f.svg, { x: 58, y: 22, w: 650, h: 230, xd: [0, 1], yd: [0, ymax], xlabel: "path position s", ylabel: "ratio to the limit", ny: 4, nx: 10 });
    g.forEach((s) => S("line", { class: "gridline", x1: p.sx(s), x2: p.sx(s), y1: p.y, y2: p.y + p.h, "stroke-dasharray": "3 3", style: "stroke: var(--vz-axis)" }, p.layer));
    p.hline(1);
    const va = p.path("s3"), aa = p.path("s1"), over = p.path("crit");
    let cur = F[0];
    addHover(p, function () {
      return { xs: cur.s, series: [{ name: "acceleration", ys: cur.a, dot: "dot1" }, { name: "velocity", ys: cur.v }] };
    }, "s");
    const per = 2.2;
    const total = (F.length - 1) * per + 0.01;
    player(root, f, total, function (t) {
      const k = Math.min(F.length - 1, Math.floor(t / per));
      const fr = k >= F.length - 1 ? 0 : ease(((t - k * per) / per - 0.6) / 0.4);
      const a = F[k], b = F[Math.min(k + 1, F.length - 1)];
      const av = lerpArr(a.a, b.a, fr), vv = lerpArr(a.v, b.v, fr);
      cur = { s: a.s, a: av, v: vv };
      aa.setAttribute("d", p.d(a.s, av));
      va.setAttribute("d", p.d(a.s, vv));
      over.setAttribute("d", p.d(a.s, av.map((v) => (v > 1.0001 ? v : null))));
      const show = fr > 0.5 ? b : a;
      const m = max(show.a);
      f.caption.innerHTML = "<b>Solve " + show.solve + ".</b> Duration " + show.duration.toFixed(3) + " s, peak acceleration " + m.toFixed(3) + "× limit. " +
        (show.solve === 1
          ? "TOPPRA satisfied every limit at the 11 gridpoints, but acceleration still overshoots between them."
          : m > 1.0001
            ? "Constraints were tightened around the overshoots and the solver ran again."
            : "Every dense sample is now within limits, so the trajectory is accepted.");
    }, { reducedPos: total, rangeLabel: "Solve" });
  };

  // Blended paths on a UR5e: the tolerance trades path accuracy for time.
  VIZ.blend = function (root, D) {
    const C = D.cases;
    const Tmax = Math.max.apply(null, C.map((c) => c.t[c.t.length - 1]));
    const vmax = 1.1 * Math.max.apply(null, C.map((c) => max(c.speed)));
    const f = figure(root, {
      title: "BlendedPath on a UR5e in MuJoCo: pick, lift, move, place, with three tolerances",
      w: 720, h: 200,
      legend: [
        { label: "tool speed, this tolerance", color: "var(--vz-s1)" },
        { label: "other tolerances", color: "var(--vz-ink2)" },
      ],
    });
    const p = new Plot(f.svg, { x: 46, y: 22, w: 664, h: 125, xd: [0, Tmax], yd: [0, vmax], xlabel: "time (s)", ylabel: "tool speed (m/s)", nx: 8, ny: 3 });
    const faint = C.map((c) => { const e = p.path("faint"); e.setAttribute("d", p.d(c.t, c.speed)); return e; });
    const sp = p.path("s1");
    let k0 = -1;
    const run = { d: C[0], dot: "dot1" };
    const fn = follow(p, [run], "speed");
    addHover(p, function () { return { xs: run.d.t, series: [{ name: "speed", ys: run.d.speed, dot: "dot1" }] }; }, "t", (v) => (+v).toFixed(3));
    videoPlayer(root, f, {
      slow: D.slow, aspect: "16 / 9", maxWidth: "560px", sources: C.map((c) => c.video), tabs: C.map((c) => c.tolerance + " rad"), rangeLabel: "Time",
      label: "Simulation of the UR5e following a blended path",
      render: function (t, k) {
        if (k !== k0) {
          k0 = k;
          run.d = C[k];
          faint.forEach((e, i) => { e.style.display = i === k ? "none" : ""; });
          sp.setAttribute("d", p.d(C[k].t, C[k].speed));
        }
        fn(t);
        const c = C[k];
        f.caption.innerHTML = "<b>tolerance = " + c.tolerance + " rad: " + c.duration.toFixed(2) + " s.</b> " +
          (k === 0
            ? "With a tight tolerance the tool slows down sharply at each corner (the dips in speed)."
            : "Larger blends cut the corners and keep more speed through them: " + Math.round(100 * (1 - c.duration / C[0].duration)) + "% faster than the tightest tolerance.");
      },
    });
  };

  // The inscribed polygon of ToolAccelerationNorm.
  VIZ.norm = function (root) {
    const sides = [4, 6, 8, 12, 16, 24, 32];
    const f = figure(root, {
      title: "Norm limits as polygons: the inscribed n-gon of ToolAccelerationNorm",
      w: 720, h: 280,
      legend: [
        { label: "exact limit |a| ≤ limit", color: "var(--vz-ink2)", style: "dash" },
        { label: "linear rows (n-gon)", color: "var(--vz-s1)", style: "box" },
        { label: "worst-case gap 1 − cos(π/n)", color: "var(--vz-s2)" },
      ],
    });
    const svg = f.svg;
    const cx = 150, cy = 130, R = 105;
    S("circle", { class: "limit", cx: cx, cy: cy, r: R }, svg);
    const poly = S("path", { class: "poly" }, svg);
    const ray = S("line", { class: "cursor", x1: cx, y1: cy }, svg);
    const dc = S("circle", { class: "dotink", r: 4.5 }, svg);
    const dp = S("circle", { class: "dot1", r: 4.5 }, svg);
    const lab = text(svg, cx, cy + R + 28, "", "lbl", "middle");
    const p = new Plot(svg, { x: 380, y: 22, w: 320, h: 200, xd: [0, 34], yd: [0, 30], xlabel: "sides n", ylabel: "largest gap to the exact limit (%)", xticks: [4, 8, 16, 24, 32], ny: 3, yfmt: (v) => v + "%" });
    const ns = [], gs = [];
    for (let n = 3; n <= 34; n += 0.25) { ns.push(n); gs.push(100 * (1 - Math.cos(Math.PI / n))); }
    p.path("s2").setAttribute("d", p.d(ns, gs));
    const pd = S("circle", { class: "dot2", r: 5.5 }, p.top);
    const per = 2;
    const total = sides.length * per - 0.01;
    player(root, f, total, function (t) {
      const k = Math.min(sides.length - 1, Math.floor(t / per));
      const n = sides[k];
      const pts = [];
      for (let i = 0; i < n; i++) { const a = (2 * Math.PI * i) / n + Math.PI / n; pts.push([cx + R * Math.cos(a), cy - R * Math.sin(a)]); }
      poly.setAttribute("d", "M" + pts.map((q) => q[0].toFixed(1) + "," + q[1].toFixed(1)).join("L") + "Z");
      const th = (t / per) * 1.3;
      const rr = R * Math.cos(Math.PI / n) / Math.cos(((th % (2 * Math.PI / n)) + 2 * Math.PI / n) % (2 * Math.PI / n) - Math.PI / n);
      ray.setAttribute("x2", cx + R * Math.cos(th)); ray.setAttribute("y2", cy - R * Math.sin(th));
      dc.setAttribute("cx", cx + R * Math.cos(th)); dc.setAttribute("cy", cy - R * Math.sin(th));
      dp.setAttribute("cx", cx + rr * Math.cos(th)); dp.setAttribute("cy", cy - rr * Math.sin(th));
      const gap = 100 * (1 - Math.cos(Math.PI / n));
      lab.textContent = "n = " + n + ": the rows allow at least " + (100 - gap).toFixed(1) + "% of the limit";
      pd.setAttribute("cx", p.sx(n)); pd.setAttribute("cy", p.sy(gap));
      f.caption.innerHTML = "<b>n = " + n + " directions.</b> A Euclidean norm bound is a disk in the tool acceleration plane. vegam replaces it with " + n + " inscribed linear constraints, staying strictly inside the disk and losing at most " + gap.toFixed(1) + "% in the worst direction." + (n === 16 ? " 16 is the default (<code>directions</code>)." : "");
    }, { reducedPos: 4 * per, rangeLabel: "Number of sides" });
  };

  const DATASET = { ur5e: "ur5e", torque: "torque", phase: "phase", stage: "phase", refine: "refine", enforcement: "enforcement", blend: "blend" };

  function init(root) {
    const name = root.getAttribute("data-viz");
    const fn = VIZ[name];
    if (!fn) return;
    const ds = name === "example" ? "example-" + root.getAttribute("data-example") : DATASET[name];
    if (!ds) { fn(root); return; }
    root.textContent = "Loading the diagram…";
    load(ds).then(function (data) { fn(root, data); }).catch(function (err) {
      root.textContent = "This diagram could not be loaded (" + err.message + ").";
    });
  }

  function start() {
    document.querySelectorAll(".vviz[data-viz]").forEach(init);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
