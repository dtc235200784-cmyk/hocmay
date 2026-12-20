// Biểu đồ SVG nhỏ gọn, không phụ thuộc thư viện ngoài.
const NS = 'http://www.w3.org/2000/svg';
export const pct = (v, d = 1) => (100 * v).toLocaleString('vi-VN', { minimumFractionDigits: d, maximumFractionDigits: d }) + '%';
export const num = (v, d = 1) => v.toLocaleString('vi-VN', { minimumFractionDigits: d, maximumFractionDigits: d });

// Nhãn trục: chỉ thêm chữ số thập phân khi vạch chia cần
const tickText = ticks => v => pct(v, ticks.every(t => Math.abs(100 * t - Math.round(100 * t)) < 1e-6) ? 0 : 1);

export function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k === 'style') e.style.cssText = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (k in e && typeof v !== 'string') e[k] = v;
    else e.setAttribute(k, v);
  }
  e.append(...kids.flat().filter(k => k != null && k !== false));
  return e;
}
export function svg(tag, attrs = {}, ...kids) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, v);
  e.append(...kids.flat().filter(Boolean));
  return e;
}

const tip = el('div', { class: 'tip', role: 'status' });
document.body.append(tip);
export function showTip(ev, ...content) {
  tip.replaceChildren(...content);
  tip.classList.add('on');
  const { width, height } = tip.getBoundingClientRect();
  tip.style.left = Math.max(8, Math.min(innerWidth - width - 8, ev.clientX + 16)) + 'px';
  tip.style.top = Math.max(8, ev.clientY - height - 14 < 8 ? ev.clientY + 18 : ev.clientY - height - 14) + 'px';
}
export const hideTip = () => tip.classList.remove('on');
export const tipRow = (color, text) => el('div', {}, el('i', { style: `--c:${color}` }), text);

// Vẽ lại khi khung đổi kích thước hoặc khi dữ liệu mới
export function mount(host, draw) {
  host.classList.add('chart');
  let width = 0;
  const redraw = () => { if (host.clientWidth) host.replaceChildren(...[draw(host.clientWidth)].flat()); };
  const ro = new ResizeObserver(() => { if (Math.abs(host.clientWidth - width) > 1) { width = host.clientWidth; redraw(); } });
  ro.observe(host);
  redraw();
  return redraw;
}

function niceTicks(lo, hi, n = 5) {
  const raw = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= raw);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(6));
  return out;
}

// groups: [tên], series: [{name, color, values:[{mean,std}]}]
export function groupedBars(W, { groups, series, height = 320, fmt = v => pct(v) }) {
  const m = { l: 44, r: 4, t: 18, b: 34 }, H = height;
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const max = Math.min(1, Math.max(...series.flatMap(s => s.values.map(v => v.mean + v.std))) * 1.08);
  const y = v => m.t + ih * (1 - v / max);
  const band = iw / groups.length;
  const bw = Math.min(24, (band - 18) / series.length - 2);
  const root = svg('svg', { height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Biểu đồ cột so sánh ' + series.map(s => s.name).join(', ') });
  const ticks = niceTicks(0, max), axis = tickText(ticks);
  for (const t of ticks) root.append(
    svg('line', { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), stroke: 'var(--grid)' }),
    Object.assign(svg('text', { x: m.l - 8, y: y(t) + 4, 'text-anchor': 'end' }), { textContent: axis(t) }));
  groups.forEach((g, gi) => {
    const x0 = m.l + band * gi + (band - series.length * (bw + 2)) / 2;
    series.forEach((s, si) => {
      const v = s.values[gi], x = x0 + si * (bw + 2), top = y(v.mean), h = y(0) - top, r = Math.min(4, h);
      root.append(svg('path', { fill: s.color, d: `M${x},${y(0)}V${top + r}q0,${-r} ${r},${-r}h${bw - 2 * r}q${r},0 ${r},${r}V${y(0)}z` }));
      if (v.std) root.append(svg('path', { stroke: 'var(--ink)', 'stroke-width': 1.5, fill: 'none', d: `M${x + bw / 2},${y(v.mean + v.std)}V${y(Math.max(0, v.mean - v.std))}` }));
    });
    root.append(Object.assign(svg('text', { x: m.l + band * (gi + .5), y: H - 10, 'text-anchor': 'middle', class: 'val' }), { textContent: g }));
    const hit = svg('rect', { x: m.l + band * gi, y: m.t, width: band, height: ih, fill: 'transparent' });
    hit.addEventListener('pointermove', e => showTip(e, el('strong', {}, g), ...series.map(s =>
      tipRow(s.color, `${s.name}: ${fmt(s.values[gi].mean)}` + (s.values[gi].std ? ` ± ${num(100 * s.values[gi].std)}` : '')))));
    hit.addEventListener('pointerleave', hideTip);
    root.append(hit);
  });
  return root;
}

// series: [{name, color, values:[số], width?}], x: [nhãn]
export function lineChart(W, { x, series, height = 280, domain, fmt = v => pct(v), xName = '', xTicks }) {
  const all = series.flatMap(s => s.values).filter(Number.isFinite);
  let [lo, hi] = domain || [Math.min(...all), Math.max(...all)];
  if (!domain) { const p = (hi - lo || .1) * .12; lo = Math.max(0, lo - p); hi = Math.min(1, hi + p); }
  const m = { l: 44, r: 12, t: 12, b: 42 }, H = height, iw = W - m.l - m.r, ih = H - m.t - m.b;
  const X = i => m.l + (x.length < 2 ? iw / 2 : iw * i / (x.length - 1)), Y = v => m.t + ih * (1 - (v - lo) / (hi - lo));
  const root = svg('svg', { height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Biểu đồ đường: ' + series.map(s => s.name).join(', ') });
  const ticks = niceTicks(lo, hi, 4), axis = tickText(ticks);
  for (const t of ticks) root.append(
    svg('line', { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), stroke: 'var(--grid)' }),
    Object.assign(svg('text', { x: m.l - 8, y: Y(t) + 4, 'text-anchor': 'end' }), { textContent: axis(t) }));
  const every = xTicks || Math.ceil(x.length / Math.max(2, Math.floor(iw / 46)));
  x.forEach((t, i) => { if (i % every === 0) root.append(Object.assign(svg('text', { x: X(i), y: H - 22, 'text-anchor': 'middle' }), { textContent: t })); });
  root.append(Object.assign(svg('text', { x: m.l + iw / 2, y: H - 3, 'text-anchor': 'middle' }), { textContent: xName }));
  for (const s of series) {
    const d = s.values.map((v, i) => `${i ? 'L' : 'M'}${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join('');
    root.append(svg('path', { d, fill: 'none', stroke: s.color, 'stroke-width': s.width || 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
    const last = s.values.length - 1;
    if (last >= 0) root.append(svg('circle', { cx: X(last), cy: Y(s.values[last]), r: 4.5, fill: s.color, stroke: 'var(--paper)', 'stroke-width': 2 }));
  }
  const cross = svg('line', { y1: m.t, y2: m.t + ih, stroke: 'var(--ink)', 'stroke-width': 1, visibility: 'hidden' });
  const hit = svg('rect', { x: m.l - 10, y: m.t, width: iw + 20, height: ih, fill: 'transparent' });
  hit.addEventListener('pointermove', e => {
    const b = root.getBoundingClientRect();
    const i = Math.max(0, Math.min(x.length - 1, Math.round(((e.clientX - b.left) * W / b.width - m.l) / iw * (x.length - 1))));
    cross.setAttribute('x1', X(i)); cross.setAttribute('x2', X(i)); cross.setAttribute('visibility', 'visible');
    showTip(e, el('strong', {}, `${xName} ${x[i]}`), ...series.filter(s => Number.isFinite(s.values[i])).map(s => tipRow(s.color, `${s.name}: ${fmt(s.values[i])}`)));
  });
  hit.addEventListener('pointerleave', () => { hideTip(); cross.setAttribute('visibility', 'hidden'); });
  root.append(cross, hit);
  return root;
}

// rows: [tên], series: [{name, color, diffs: [[số theo seed]], means: [số]}], đơn vị là điểm phần trăm
export function diffDots(W, { rows, series }) {
  const rh = 30, gap = 18, m = { l: Math.min(110, W * 0.22), r: 64, t: 6, b: 40 };
  const band = series.length * rh + gap, H = m.t + m.b + rows.length * band, iw = W - m.l - m.r;
  const top = Math.max(0.005, ...series.flatMap(s => s.diffs.flat().map(Math.abs))) * 1.12;
  const X = v => m.l + iw * (v + top) / (2 * top);
  const root = svg('svg', { height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Chênh lệch từng seed so với SimCLR' });
  const text = (x, y, t, a = {}) => Object.assign(svg('text', { x, y, ...a }), { textContent: t });
  const sign = v => (v > 0 ? '+' : v < 0 ? '−' : '') + num(Math.abs(100 * v));
  for (const t of niceTicks(-top, top, W < 560 ? 4 : 8)) root.append(
    svg('line', { x1: X(t), x2: X(t), y1: m.t, y2: H - m.b, stroke: t ? 'var(--grid)' : 'var(--ink)', 'stroke-width': t ? 1 : 1.5 }),
    text(X(t), H - 20, sign(t), { 'text-anchor': 'middle' }));
  root.append(text(m.l + iw / 2, H - 2, 'Điểm phần trăm so với SimCLR', { 'text-anchor': 'middle' }));
  rows.forEach((name, r) => {
    const y0 = m.t + r * band + gap / 2;
    root.append(text(0, y0 + series.length * rh / 2 + 5, name, { class: 'val' }));
    series.forEach((s, k) => {
      const y = y0 + (k + .5) * rh, mean = s.means[r];
      for (const d of s.diffs[r]) root.append(svg('circle', { cx: X(d), cy: y, r: 5, fill: s.color, 'fill-opacity': .5, stroke: 'var(--paper)', 'stroke-width': 1.5 }));
      root.append(svg('rect', { x: X(mean) - 2.5, y: y - 11, width: 5, height: 22, rx: 2, fill: s.color }), text(W - m.r + 12, y + 5, sign(mean), { class: 'val' }));
      const hit = svg('rect', { x: m.l, y: y - rh / 2, width: iw, height: rh, fill: 'transparent' });
      hit.addEventListener('pointermove', e => showTip(e, el('strong', {}, name), tipRow(s.color, `${s.name}: trung bình ${sign(mean)}`), el('div', {}, 'Từng seed: ' + s.diffs[r].map(sign).join('; '))));
      hit.addEventListener('pointerleave', hideTip);
      root.append(hit);
    });
  });
  return root;
}

// Dạng của một hàm trọng số, trục tung là trọng số tương đối từ 0 tới 1
export function curve(W, { f, x: [a, b], left, right, height = 170 }) {
  const t = 22, base = height - 26, n = 80, X = i => W * i / n, Y = v => t + (base - t) * (1 - v);
  const d = Array.from({ length: n + 1 }, (_, i) => `${i ? 'L' : 'M'}${X(i).toFixed(1)},${Y(f(a + (b - a) * i / n)).toFixed(1)}`).join('');
  const text = (at, y, s, anchor) => Object.assign(svg('text', { x: at, y, 'text-anchor': anchor }), { textContent: s });
  return svg('svg', { height, viewBox: `0 0 ${W} ${height}`, role: 'img', 'aria-label': `Trọng số thay đổi từ ${left.toLowerCase()} tới ${right.toLowerCase()}` },
    svg('path', { d: `${d}V${base}H0z`, fill: 'var(--sky)' }), svg('path', { d, fill: 'none', stroke: 'var(--solid)', 'stroke-width': 3, 'stroke-linejoin': 'round' }),
    text(0, 12, 'Trọng số', 'start'), text(0, height - 6, left, 'start'), text(W, height - 6, right, 'end'));
}
