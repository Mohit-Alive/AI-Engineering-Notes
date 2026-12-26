// sketch.js: draws hand-made strokes around page elements (boxes, highlighter, underlines, circles, arrows).
// Markup:  data-box="blue" [data-fill="hl-y"] [data-dash]   class="hl" data-h="y|g|p|b|o"   class="ul" [data-u="red"] [data-double]
//          class="circ" [data-c="red"]   <i class="arr" data-from="id" data-to="id" data-fs="r|l|t|b|c" data-ts="..." data-c="ink" data-curve=".2"></i>
//          class="strike"   <svg class="ill"> ... <g class="hand"> strokes get a hand-drawn wobble (vector).
(function () {
  const NS = "http://www.w3.org/2000/svg";
  let seed = 11;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const j = (a) => (rnd() * 2 - 1) * a;
  const f = (v) => v.toFixed(1);
  const col = (name, fallback) => {
    if (!name) return fallback;
    if (name.startsWith("#") || name.startsWith("rgb")) return name;
    return getComputedStyle(document.documentElement).getPropertyValue("--" + name).trim() || name;
  };
  let svg, page, pr;

  function path(d, o) {
    const p = document.createElementNS(NS, "path");
    p.setAttribute("d", d);
    p.setAttribute("fill", o.fill || "none");
    p.setAttribute("stroke", o.stroke || "none");
    p.setAttribute("stroke-width", o.w || 1.2);
    p.setAttribute("stroke-linecap", o.cap || "round");
    p.setAttribute("stroke-linejoin", "round");
    if (o.op != null) p.setAttribute("opacity", o.op);
    if (o.dash) p.setAttribute("stroke-dasharray", o.dash);
    svg.appendChild(p);
    return p;
  }
  function seg(x1, y1, x2, y2, amp) {
    const len = Math.hypot(x2 - x1, y2 - y1) || 1;
    const a = amp != null ? amp : Math.min(1.5, len * 0.01 + 0.45);
    const sx = x1 + j(a), sy = y1 + j(a), ex = x2 + j(a), ey = y2 + j(a);
    const nx = -(ey - sy) / len, ny = (ex - sx) / len, bow = j(Math.min(2.2, len * 0.012));
    const mx = (sx + ex) / 2 + nx * bow, my = (sy + ey) / 2 + ny * bow;
    return `M${f(sx)} ${f(sy)} Q${f(mx)} ${f(my)} ${f(ex)} ${f(ey)}`;
  }
  function rect(x, y, w, h, o) {
    if (o.fill) {
      const q = [[x + j(1.5), y + j(1.5)], [x + w + j(1.5), y + j(1.5)], [x + w + j(1.5), y + h + j(1.5)], [x + j(1.5), y + h + j(1.5)]];
      path("M" + q.map((p) => p.map(f).join(" ")).join(" L") + "Z", { fill: o.fill });
    }
    if (o.stroke) {
      let d = "";
      const passes = o.passes || 2;
      for (let i = 0; i < passes; i++) {
        const e = i ? 1.2 : 0; // second pass overshoots the corners a little
        d += seg(x - e, y, x + w + e, y) + seg(x + w, y - e, x + w, y + h + e) + seg(x + w + e, y + h, x - e, y + h) + seg(x, y + h + e, x, y - e);
      }
      path(d, { stroke: o.stroke, w: o.w || 1.05, dash: o.dash });
    }
  }
  function ellipse(cx, cy, rx, ry, o) {
    const start = rnd() * Math.PI * 2, n = 26, over = 0.3 + rnd() * 0.35, pts = [];
    for (let i = 0; i <= n; i++) {
      const t = start + ((Math.PI * 2 + over) * i) / n, r = 1 + j(0.05);
      pts.push([cx + Math.cos(t) * rx * r, cy + Math.sin(t) * ry * r]);
    }
    let d = "M" + pts[0].map(f).join(" ");
    for (let i = 1; i < pts.length - 1; i++) d += ` Q${f(pts[i][0])} ${f(pts[i][1])} ${f((pts[i][0] + pts[i + 1][0]) / 2)} ${f((pts[i][1] + pts[i + 1][1]) / 2)}`;
    path(d, { stroke: o.stroke, w: o.w || 1.2 });
  }
  function arrow(x1, y1, x2, y2, o) {
    const len = Math.hypot(x2 - x1, y2 - y1) || 1, nx = -(y2 - y1) / len, ny = (x2 - x1) / len, c = o.curve || 0;
    const cx = (x1 + x2) / 2 + nx * c * len + j(1.2), cy = (y1 + y2) / 2 + ny * c * len + j(1.2);
    path(`M${f(x1)} ${f(y1)} Q${f(cx)} ${f(cy)} ${f(x2)} ${f(y2)}`, { stroke: o.stroke, w: o.w || 1.25, dash: o.dash });
    const ang = Math.atan2(y2 - cy, x2 - cx), hl = o.head || 6.5;
    const a1 = ang + Math.PI * 0.83 + j(0.07), a2 = ang - Math.PI * 0.83 + j(0.07);
    path(`M${f(x2 + Math.cos(a1) * hl)} ${f(y2 + Math.sin(a1) * hl)} L${f(x2)} ${f(y2)} L${f(x2 + Math.cos(a2) * hl)} ${f(y2 + Math.sin(a2) * hl)}`, { stroke: o.stroke, w: o.w || 1.25 });
  }
  const box = (el) => { const r = el.getBoundingClientRect(); return { x: r.left - pr.left, y: r.top - pr.top, w: r.width, h: r.height }; };
  function anchor(b, side, pad) {
    switch (side) {
      case "l": return [b.x - pad, b.y + b.h / 2];
      case "r": return [b.x + b.w + pad, b.y + b.h / 2];
      case "t": return [b.x + b.w / 2, b.y - pad];
      case "b": return [b.x + b.w / 2, b.y + b.h + pad];
      default: return [b.x + b.w / 2, b.y + b.h / 2];
    }
  }

  function draw() {
    page = document.querySelector(".page");
    pr = page.getBoundingClientRect();
    svg = document.createElementNS(NS, "svg");
    svg.setAttribute("class", "sketch");
    svg.setAttribute("width", pr.width); svg.setAttribute("height", pr.height);
    page.prepend(svg);
    // ruled notebook lines, every 18pt (24px)
    const rule = col("rule");
    for (let y = 58; y < pr.height - 8; y += 24) path(`M0 ${y} L${f(pr.width)} ${y}`, { stroke: rule, w: 0.9 });
    path(`M48.7 0 L48.7 ${f(pr.height)}`, { stroke: "rgba(214, 80, 80, .4)", w: 1.3 }); // red margin line (36pt)

    document.querySelectorAll("[data-fill]:not([data-box])").forEach((el) => { const b = box(el); rect(b.x, b.y, b.w, b.h, { fill: col(el.dataset.fill) }); });
    document.querySelectorAll("[data-box]").forEach((el) => {
      const b = box(el);
      rect(b.x, b.y, b.w, b.h, { stroke: col(el.dataset.box, "#1d2742"), fill: el.dataset.fill ? col(el.dataset.fill) : null, dash: el.hasAttribute("data-dash") ? "4 3" : null, w: +(el.dataset.w || 1.05) });
    });
    // highlighter goes on top of the ink as see-through colour (stays vector in PDF; no blend modes)
    const under = svg;
    svg = document.createElementNS(NS, "svg");
    svg.setAttribute("class", "sketch"); svg.setAttribute("width", pr.width); svg.setAttribute("height", pr.height);
    svg.style.zIndex = 5;
    page.append(svg);
    document.querySelectorAll(".hl").forEach((el) => {
      const c = col("hl-" + (el.dataset.h || "y"));
      if (el.closest(".sticky, .receipt")) { // tilted notes are their own layer: paint the highlighter right behind the words
        Object.assign(el.style, { backgroundColor: c, borderRadius: "1.5pt", padding: "0 1.5pt", boxDecorationBreak: "clone", webkitBoxDecorationBreak: "clone" });
        return;
      }
      for (const r of el.getClientRects()) {
        const x = r.left - pr.left, y = r.top - pr.top, h = r.height;
        path(`M${f(x - 1.5)} ${f(y + h * 0.58 + j(0.8))} L${f(x + r.width + 1.5)} ${f(y + h * 0.55 + j(0.8))}`, { stroke: c, w: h * 0.62, cap: "butt" });
      }
    });
    svg = under;
    document.querySelectorAll(".ul").forEach((el) => {
      const c = col(el.dataset.u, "#c2352b");
      for (const r of el.getClientRects()) {
        const x = r.left - pr.left, y = r.bottom - pr.top - 1;
        path(seg(x - 1, y, x + r.width + 2, y + j(0.8), 0.6), { stroke: c, w: 1.3 });
        if (el.hasAttribute("data-double")) path(seg(x + 2, y + 2.6, x + r.width, y + 2.6, 0.6), { stroke: c, w: 1.0 });
      }
    });
    document.querySelectorAll(".strike").forEach((el) => {
      const b = box(el);
      path(seg(b.x - 1, b.y + b.h * 0.55, b.x + b.w + 1, b.y + b.h * 0.5, 0.5), { stroke: col(el.dataset.c, "#c2352b"), w: 1.3 });
    });
    document.querySelectorAll(".circ").forEach((el) => {
      const b = box(el);
      ellipse(b.x + b.w / 2, b.y + b.h / 2, b.w / 2 + 6, b.h / 2 + 4, { stroke: col(el.dataset.c, "#c2352b"), w: 1.2 });
    });
    document.querySelectorAll("i.arr").forEach((el) => {
      const a = document.getElementById(el.dataset.from), b = document.getElementById(el.dataset.to);
      if (!a || !b) return;
      const pad = +(el.dataset.pad || 4);
      const [x1, y1] = anchor(box(a), el.dataset.fs || "r", pad), [x2, y2] = anchor(box(b), el.dataset.ts || "l", pad);
      arrow(x1 + +(el.dataset.dx1 || 0), y1 + +(el.dataset.dy1 || 0), x2 + +(el.dataset.dx2 || 0), y2 + +(el.dataset.dy2 || 0),
        { stroke: col(el.dataset.c, "#1d2742"), curve: +(el.dataset.curve || 0), dash: el.hasAttribute("data-dash") ? "4 3" : null });
    });
    // hand-drawn wobble for illustration strokes: displace the geometry itself (vector, no image filter)
    const ph = [rnd() * 6.3, rnd() * 6.3, rnd() * 6.3, rnd() * 6.3, rnd() * 6.3, rnd() * 6.3];
    const A = 1.05;
    const wob = (x, y) => [
      x + A * (Math.sin(x * 0.083 + ph[0]) + Math.sin(y * 0.117 + ph[1]) + 0.6 * Math.sin((x + y) * 0.23 + ph[2])) / 2.6,
      y + A * (Math.sin(y * 0.091 + ph[3]) + Math.sin(x * 0.109 + ph[4]) + 0.6 * Math.sin((x - y) * 0.21 + ph[5])) / 2.6];
    const toD = (el) => {
      const g = (a) => +el.getAttribute(a) || 0, tag = el.tagName.toLowerCase();
      if (tag === "path") return el.getAttribute("d");
      if (tag === "line") return `M${g("x1")} ${g("y1")} L${g("x2")} ${g("y2")}`;
      if (tag === "rect") {
        const x = g("x"), y = g("y"), w = g("width"), h = g("height"), r = Math.min(g("rx"), w / 2, h / 2);
        if (!r) return `M${x} ${y} H${x + w} V${y + h} H${x} Z`;
        return `M${x + r} ${y} H${x + w - r} Q${x + w} ${y} ${x + w} ${y + r} V${y + h - r} Q${x + w} ${y + h} ${x + w - r} ${y + h} H${x + r} Q${x} ${y + h} ${x} ${y + h - r} V${y + r} Q${x} ${y} ${x + r} ${y} Z`;
      }
      if (tag === "circle" || tag === "ellipse") {
        const cx = g("cx"), cy = g("cy"), rx = tag === "circle" ? g("r") : g("rx"), ry = tag === "circle" ? g("r") : g("ry");
        return `M${cx - rx} ${cy} A${rx} ${ry} 0 1 0 ${cx + rx} ${cy} A${rx} ${ry} 0 1 0 ${cx - rx} ${cy} Z`;
      }
      return null;
    };
    document.querySelectorAll("svg.ill .hand").forEach((grp) => {
      grp.querySelectorAll("path, rect, circle, ellipse, line").forEach((el) => {
        const d = toD(el);
        if (!d) return;
        const subs = d.match(/M[^M]*/g) || [d];
        let out = "";
        for (const sub of subs) {
          const tmp = document.createElementNS(NS, "path");
          tmp.setAttribute("d", sub);
          el.ownerSVGElement.appendChild(tmp);
          const L = tmp.getTotalLength(), closed = /z\s*$/i.test(sub.trim());
          const n = Math.max(2, Math.ceil(L / 2.5));
          for (let i = 0; i <= n; i++) {
            const p = tmp.getPointAtLength((L * i) / n), q = wob(p.x, p.y);
            out += (i ? " L" : " M") + f(q[0]) + " " + f(q[1]);
          }
          if (closed) out += " Z";
          tmp.remove();
        }
        const np = document.createElementNS(NS, "path");
        for (const a of el.attributes) if (!["d", "x", "y", "width", "height", "rx", "ry", "cx", "cy", "r", "x1", "y1", "x2", "y2"].includes(a.name)) np.setAttribute(a.name, a.value);
        // inherit group styling explicitly where the element had none
        np.setAttribute("d", out.trim());
        np.setAttribute("stroke-linejoin", "round");
        el.replaceWith(np);
      });
    });
    document.body.setAttribute("data-drawn", "1");
  }
  // draw as soon as fonts are ready (no requestAnimationFrame: headless print can fire before the next frame)
  document.fonts.ready.then(draw);
})();
