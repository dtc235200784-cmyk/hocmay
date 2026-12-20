// Hai hình vẽ lực đẩy: bông hoa ảnh thật quanh một neo, và minh họa trên đường tròn đơn vị.
const GOLDEN = Math.PI * (3 - Math.sqrt(5));
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;

export function fit(canvas) {
  const r = Math.min(2, devicePixelRatio || 1), g = canvas.getContext('2d');
  canvas.width = Math.round(canvas.clientWidth * r);
  canvas.height = Math.round(canvas.clientHeight * r);
  g.setTransform(r, 0, 0, r, 0, 0);
  g.imageSmoothingQuality = 'high';
  return [g, canvas.clientWidth, canvas.clientHeight];
}
export const stamp = (g, sheet, cols, i, x, y, s) =>
  g.drawImage(sheet, (i % cols) * 28, Math.floor(i / cols) * 28, 28, 28, x - s / 2, y - s / 2, s, s);

// Chuyển mượt một mảng số tới giá trị mới
export function tween(paint) {
  let cur = [], from = [], to = [], k = 1, raf = 0, last = 0;
  const tick = t => {
    k = Math.min(1, k + Math.min(0.05, (t - last) / 1000) / 0.55);
    last = t;
    const e = 1 - (1 - k) ** 3;
    cur = to.map((v, i) => from[i] + (v - from[i]) * e);
    paint(cur);
    raf = k < 1 ? requestAnimationFrame(tick) : 0;
  };
  return values => {
    if (still || cur.length !== values.length) { cur = values; paint(cur); return; }
    from = cur;
    to = values;
    k = 0;
    last = performance.now();
    if (!raf) raf = requestAnimationFrame(tick);
  };
}

// Ảnh giống neo nhất nằm trong cùng, khoảng cách tăng theo thứ hạng độ giống; kích thước theo lực đẩy
export function createBloom(canvas, { base, hot, ink, cols, onHover, onLeave }) {
  let d = null, order = [], method = 'ans', spots = [];
  const paint = push => {
    if (!canvas.clientWidth) return;
    const [g, W, H] = fit(canvas), R = Math.min(W, H) / 2 - 12, c = R / Math.sqrt(order.length + 7);
    g.strokeStyle = '#a9c8ff';
    for (const n of [64, 128, 255]) {
      g.globalAlpha = 0.2;
      g.beginPath();
      g.arc(W / 2, H / 2, c * Math.sqrt(n + 7), 0, 7);
      g.stroke();
    }
    spots = order.map((i, n) => {
      const r = c * Math.sqrt(n + 7), a = n * GOLDEN, v = push[n];
      return { i, v, x: W / 2 + r * Math.cos(a), y: H / 2 + r * Math.sin(a), s: c * (0.95 + 3.3 * v), same: d.labels[i] === d.anchor.label };
    });
    for (const q of [...spots].sort((a, b) => a.v - b.v)) {
      g.globalAlpha = q.same ? 0.5 + 0.5 * q.v : 0.28 + 0.72 * q.v;
      stamp(g, q.same ? hot : base, cols, d.ids[q.i], q.x, q.y, q.s);
    }
    g.globalAlpha = 1;
    g.fillStyle = '#fff';
    g.beginPath();
    g.arc(W / 2, H / 2, c * 2.15, 0, 7);
    g.fill();
    stamp(g, ink, cols, d.anchor.id, W / 2, H / 2, c * 3);
  };
  const run = tween(paint);
  const target = () => {
    const top = Math.max(...Object.values(d.share).flat());
    return order.map(i => Math.sqrt(d.share[method][i] / top));
  };
  canvas.addEventListener('pointermove', e => {
    const b = canvas.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top;
    const hit = spots.filter(q => Math.hypot(q.x - x, q.y - y) < Math.max(9, q.s / 2)).sort((p, q) => q.v - p.v)[0];
    if (hit) onHover(hit.i, e); else onLeave();
  });
  canvas.addEventListener('pointerleave', onLeave);
  return {
    set(data) { d = data; order = d.ids.map((_, i) => i).sort((a, b) => d.sim[b] - d.sim[a]); run(target()); },
    setMethod(m) { method = m; if (d) run(target()); },
    redraw() { if (d) paint(target()); },
  };
}

// toy: { pts: [{k, a}], groups: [[tên, số điểm, góc giữa, rộng, [ảnh], góc đặt nhãn?]] }, shares() -> [{i, p, fn}]
export function createRing(canvas, { base, hot, ink, cols, toy, state, shares, font, onPick }) {
  let pos = [], R = 1;
  const inGroup = toy.pts.map((p, i) => toy.pts.slice(0, i).filter(q => q.k === p.k).length);
  const paint = push => {
    if (!canvas.clientWidth) return;
    const [g, W, H] = fit(canvas), s = W * 0.056, cx = W / 2;
    R = Math.min(W / 2 - s * 3.5 - 14, (H - s * 3.5 - 34) / 2);
    const cy = H - R - 14;
    const at = (a, r) => [cx + r * Math.cos(a), cy + r * Math.sin(a)], A = toy.pts[state.anchor], [ax, ay] = at(A.a, R);
    g.strokeStyle = 'rgb(169 200 255 / .5)';
    g.lineWidth = 1.5;
    g.beginPath();
    g.arc(cx, cy, R, 0, 7);
    g.stroke();
    const seq = toy.pts.map((_, i) => i).filter(i => i !== state.anchor).sort((i, j) => push[i] - push[j]);
    g.lineCap = 'round';
    for (const i of seq) {
      const p = toy.pts[i], [x, y] = at(p.a, R), v = push[i], same = p.k === A.k;
      g.globalAlpha = 0.07 + 0.85 * v;
      g.strokeStyle = same ? '#ff7d9c' : '#fff';
      g.lineWidth = 0.6 + 6 * v * v;
      g.beginPath();
      g.moveTo(ax, ay);
      g.quadraticCurveTo(cx + ((ax + x) / 2 - cx) * 0.4, cy + ((ay + y) / 2 - cy) * 0.4, x, y);
      g.stroke();
    }
    g.globalAlpha = 1;
    pos = toy.pts.map((p, i) => {
      const me = i === state.anchor, same = p.k === A.k, imgs = toy.groups[p.k][4], n = inGroup[i];
      const [x, y] = at(p.a, R), [px, py] = at(p.a, R + s * (0.85 + (toy.groups[p.k][1] > 4 ? n % 3 : 0) * 0.95));
      g.fillStyle = same ? '#ff7d9c' : '#fff';
      g.beginPath();
      g.arc(x, y, me ? 6 : 3.2, 0, 7);
      g.fill();
      if (me) {
        g.fillStyle = '#fff';
        g.beginPath();
        g.arc(px, py, s * 0.95, 0, 7);
        g.fill();
      }
      stamp(g, me ? ink : same ? hot : base, cols, imgs[n % imgs.length], px, py, me ? s * 1.35 : s * 1.05);
      return [px, py, x, y];
    });
    g.fillStyle = '#fff';
    g.font = `600 ${W < 480 ? 13 : 15}px ${font}`;
    toy.groups.forEach(([name, n, mid, , , place]) => {
      const a = (place || mid) * Math.PI / 180, [x, y] = at(a, R + s * (place ? 1 : n > 4 ? 3.35 : 1.8)), text = `${name}: ${n} ảnh`, w = g.measureText(text).width;
      g.textAlign = 'left';
      const left = Math.cos(a) > 0.35 ? x : Math.cos(a) < -0.35 ? x - w : x - w / 2;
      g.fillText(text, Math.max(4, Math.min(W - w - 4, left)), Math.min(H - 6, y + (Math.sin(a) > 0 ? 12 : -2)));
    });
  };
  const run = tween(paint);
  const target = () => {
    const list = shares(), top = Math.max(...list.map(s => s.p)), out = new Array(toy.pts.length).fill(0);
    for (const s of list) out[s.i] = Math.sqrt(s.p / top);
    return out;
  };
  canvas.addEventListener('click', e => {
    const b = canvas.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top;
    let best = -1, near = 26;
    pos.forEach((p, i) => {
      const q = Math.min(Math.hypot(p[0] - x, p[1] - y), Math.hypot(p[2] - x, p[3] - y));
      if (q < near) { near = q; best = i; }
    });
    if (best >= 0) onPick(best);
  });
  return { update: () => run(target()), redraw: () => paint(target()) };
}
