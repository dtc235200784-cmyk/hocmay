import { el, pct, num, mount, showTip, hideTip, groupedBars, lineChart, curve, diffDots } from './charts.js';
import { pushShare } from './weights.js';
import { createGlobe } from './globe.js';
import { createBloom, createRing, fit, stamp, tween } from './force.js';
import { stories } from './story.js';

const $ = id => document.getElementById(id);
const M = {
  simclr: { name: 'SimCLR', color: 'var(--simclr)' },
  hcl: { name: 'HCL', color: 'var(--hcl)' },
  ans: { name: 'ANS-CL', color: 'var(--ans)' },
};
const MK = Object.keys(M);
const FONT = '"Be Vietnam Pro", "Segoe UI", sans-serif';
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const int = v => v.toLocaleString('vi-VN');

async function getJSON(url, options) {
  const r = await fetch(url, options);
  if (!r.ok) {
    const d = await r.json().catch(() => ({}));
    throw new Error(typeof d.detail === 'string' ? d.detail : 'Giá trị nhập vào không hợp lệ');
  }
  return r.json();
}
const post = (url, body) => getJSON(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
const loadImage = src => new Promise((ok, no) => {
  const i = new Image();
  i.onload = () => ok(i);
  i.onerror = no;
  i.src = src;
});

const [meta, maps, results, info] = await Promise.all(
  ['gen/meta.json', 'gen/maps.json', 'gen/results.json', 'thong_tin.json'].map(f => getJSON('/static/' + f, { cache: 'no-cache' })));
const [ltImg, testImg, viewsImg] = await Promise.all(['lt', 'test', 'views'].map(n => loadImage(`/static/gen/${n}.png`)));
const cls = meta.classes;
const signed = v => (v > 0 ? '+' : v < 0 ? '−' : '') + num(Math.abs(v) * 100);

// Nhóm nút chọn một trong nhiều
function seg(host, items, value, onPick) {
  const draw = v => host.replaceChildren(...items.map(([k, label, color]) =>
    el('button', { type: 'button', 'aria-pressed': String(k === v), onclick: () => { draw(k); onPick(k); } },
      color ? el('i', { style: `--c:${color}` }) : null, label)));
  draw(value);
}
const methodItems = MK.map(k => [k, M[k].name, M[k].color]);
const SAME = '#ff7d9c', NAVY = '#0b2a66';

// Ảnh thu nhỏ cắt từ ảnh ghép
function setThumb(t, sheet, i, size) {
  const img = sheet === 'lt' ? ltImg : testImg;
  t.replaceChildren(el('i', {
    style: `background-image:url(${img.src});background-position:${-(i % meta.cols) * 28}px ${-Math.floor(i / meta.cols) * 28}px;transform:scale(${size / 28})`,
  }));
}
function thumb(sheet, i, size, tag = 'span', props = {}) {
  const t = el(tag, { class: 'thumb', ...props });
  setThumb(t, sheet, i, size);
  return t;
}
function tint(img, color) {
  const c = el('canvas');
  c.width = img.width;
  c.height = img.height;
  const g = c.getContext('2d');
  g.drawImage(img, 0, 0);
  g.globalCompositeOperation = 'source-in';
  g.fillStyle = color;
  g.fillRect(0, 0, c.width, c.height);
  return c;
}

// Ảnh ghép nhuộm sẵn ba màu: trắng cho nền xanh, hồng cho ảnh cùng lớp, xanh đậm cho nền trắng
const paints = img => ({ base: tint(img, '#fff'), hot: tint(img, SAME), ink: tint(img, NAVY), cols: meta.cols });
const ltSheet = paints(ltImg), testSheet = paints(testImg);

/* ---------- Tổng quan ---------- */
const setting = results.settings[0];
const counts = meta.order.map(c => meta.counts[c]);
const total = counts.reduce((a, b) => a + b, 0);
{
  $('pileTitle').textContent = `Lớp nhiều nhất có ${int(counts[0])} ảnh, lớp ít nhất chỉ có ${counts[9]}`;
  $('pileText').textContent = `Mỗi ảnh nhỏ đại diện cho 10 ảnh thật. Trong một lô ngẫu nhiên, ảnh lớp ${cls[meta.order[0]]} gặp khoảng ${pct(counts[0] / total, 0)} mẫu âm cùng lớp với nó, còn ảnh lớp ${cls[meta.order[9]]} chỉ gặp ${pct(counts[9] / total)}. Dùng chung một cách chọn mẫu âm cho cả hai là không hợp lý.`;
  const who = [
    info.sinh_vien && `Sinh viên thực hiện: ${info.sinh_vien}`, info.lop && `Lớp: ${info.lop}`,
    info.giang_vien && `Giảng viên hướng dẫn: ${info.giang_vien}`, info.truong,
  ].filter(Boolean);
  $('who').hidden = !who.length;
  $('who').append(...who.flatMap((t, i) => (i ? [el('br'), t] : [t])));
}

const globe = createGlobe($('globe'), {
  ...testSheet, labels: meta.test_labels, maps, start: 'ans',
  onHover: (i, e) => {
    const c = meta.test_labels[i];
    showTip(e, thumb('test', i, 84), el('strong', {}, cls[c]), el('div', {}, `${int(meta.counts[c])} ảnh khi huấn luyện`));
  },
  onLeave: hideTip,
});
seg($('mapMethod'), methodItems, 'ans', globe.setModel);
seg($('mapShape'), [[false, 'Quả cầu'], [true, 'Trải phẳng']], false, v => {
  globe.setFlat(v);
  $('globe').classList.toggle('flat', v);
  $('spin').disabled = v;
});
seg($('mapClass'), [[null, 'Tất cả'], ...meta.order.map(c => [c, cls[c]])], null, globe.setClass);
const spinText = () => { $('spin').textContent = globe.spin ? 'Dừng xoay' : 'Tự xoay'; };
$('spin').onclick = () => { globe.setSpin(!globe.spin); spinText(); };
spinText();
{
  const art = stories({ views: tint(viewsImg, '#fff'), test: testSheet.base, testHot: testSheet.hot, testInk: testSheet.ink }, meta.cols);
  document.querySelectorAll('[data-story]').forEach(d => d.append(art[d.dataset.story]));
}

const ltByClass = cls.map((_, c) => meta.lt_labels.flatMap((l, i) => (l === c ? [i] : [])));
function drawPile() {
  const c = $('pile');
  if (!c.clientWidth) return;
  const W = c.clientWidth, small = W < 620, col = W / 10, gap = Math.min(26, col * 0.18), per = small ? 4 : 8, s = (col - gap) / per;
  const tiles = counts.map(n => Math.max(1, Math.round(n / 10)));
  const top = 30, pile = Math.ceil(tiles[0] / per) * s, base = top + pile;
  c.style.height = base + (W < 1000 ? 62 : 34) + 'px';
  const [g] = fit(c);
  meta.order.forEach((k, r) => {
    const x0 = r * col, rows = Math.ceil(tiles[r] / per), ids = ltByClass[k];
    for (let t = 0; t < tiles[r]; t++) {
      stamp(g, ltSheet.ink, meta.cols, ids[t % ids.length], x0 + (t % per + 0.5) * s, base - (Math.floor(t / per) + 0.5) * s, s * 0.96);
    }
    g.fillStyle = css('--ink');
    g.font = `800 ${small ? 13 : 20}px ${FONT}`;
    g.fillText(int(counts[r]), x0, base - rows * s - 8);
    g.fillRect(x0, base + 4, col - gap, 2);
    g.font = `500 ${small ? 11 : 14}px ${FONT}`;
    g.fillStyle = css('--mute');
    const lines = [''];
    for (const w of cls[k].split(' ')) {
      const t = (lines.at(-1) + ' ' + w).trim();
      if (lines.at(-1) && g.measureText(t).width > col - 4) lines.push(w); else lines[lines.length - 1] = t;
    }
    lines.forEach((t, i) => g.fillText(t, x0, base + 23 + i * (small ? 14 : 18)));
  });
  c.setAttribute('aria-label', 'Số ảnh mỗi lớp: ' + meta.order.map((k, r) => `${cls[k]} ${counts[r]}`).join(', '));
}

/* ---------- Phương pháp: minh họa 2D ---------- */
const toy = (() => {
  // [tên, số điểm, góc giữa, bề rộng, ảnh minh họa trong test.png] theo độ
  const groups = [
    ['Giày', 32, 232, 112, [13, 80, 96, 102, 28, 19, 112, 116, 4]], ['Áo len', 15, 314, 66, [14, 24, 55, 91, 126, 8]],
    ['Quần', 8, 28, 44, [71, 110, 178, 191], 357], ['Túi', 3, 160, 18, [67, 106, 60]],
  ];
  let st = 7;
  const rnd = () => (st = (st * 16807) % 2147483647) / 2147483647;
  const pts = groups.flatMap(([, n, mid, w], k) => Array.from({ length: n }, (_, i) =>
    ({ k, a: (mid + ((i + 0.5) / n - 0.5) * w + (rnd() - 0.5) * w / n) * Math.PI / 180 })));
  const cos = (p, q) => Math.cos(p.a - q.a);
  const rho = pts.map(p => Math.min(0.5, Math.max(1 / pts.length,
    pts.reduce((t, q) => t + 1 / (1 + Math.exp((0.82 - cos(p, q)) / 0.05)), 0) / pts.length)));
  return { groups, pts, rho, cos };
})();
const DEF = results.defaults;
const cir = { ...DEF, method: 'ans', anchor: 26, tau: 0.3 };
function toyShares(method) {
  const a = toy.pts[cir.anchor], idx = toy.pts.map((_, i) => i).filter(i => i !== cir.anchor);
  const p = pushShare(method, idx.map(i => toy.cos(a, toy.pts[i])), toy.rho[cir.anchor], idx.map(i => toy.rho[i]), cir);
  return idx.map((i, n) => ({ i, p: p[n], fn: toy.pts[i].k === a.k }));
}
function meters(host, values, digits = 0) {
  if (host.children.length !== MK.length) {
    host.replaceChildren(...MK.map(k => el('div', { class: 'meter', style: `--c:${M[k].color}` },
      el('span', {}, M[k].name), el('span', { class: 'track' }, el('i')), el('b'))));
  }
  MK.forEach((k, n) => {
    host.children[n].querySelector('i').style.width = 100 * values[k] + '%';
    host.children[n].querySelector('b').textContent = pct(values[k], digits);
  });
}
const ring = createRing($('circle'), {
  ...testSheet, toy, state: cir, font: FONT, shares: () => toyShares(cir.method),
  onPick: i => { cir.anchor = i; drawCircle(); },
});
function drawCircle() {
  ring.update();
  meters($('circleMeters'), Object.fromEntries(MK.map(k => [k, toyShares(k).reduce((t, s) => t + (s.fn ? s.p : 0), 0)])));
}
seg($('circleMethod'), methodItems, 'ans', k => { cir.method = k; drawCircle(); });
mount($('plotK'), W => curve(W, { f: x => 1 / (1 + Math.exp(x / 0.05)), x: [-0.3, 0.3], left: 'Khác neo', right: 'Giống neo' }));
mount($('plotH'), W => curve(W, { f: x => Math.exp(DEF.beta * (x - 1) / 0.2), x: [0, 1], left: 'Khác neo', right: 'Giống neo' }));
mount($('plotR'), W => curve(W, { f: x => 0.02 / x, x: [0.02, 0.4], left: 'Vùng thưa', right: 'Vùng đông' }));
function slider(id, label, obj, key, max, onInput) {
  const out = el('output', { for: id }, num(obj[key], 1));
  return el('label', { class: 'field', for: id }, el('span', {}, label, out), el('input', {
    type: 'range', id, min: '0', max: String(max), step: '0.1', value: String(obj[key]),
    oninput: e => { obj[key] = +e.target.value; out.textContent = num(obj[key], 1); onInput(); },
  }));
}
$('circleSliders').append(
  slider('cBeta', 'β, ưu tiên mẫu khó', cir, 'beta', 3, drawCircle),
  slider('cGamma', 'γ, ưu tiên vùng thưa', cir, 'gamma', 2, drawCircle));

/* ---------- Soi mẫu âm ---------- */
const ins = { anchor: ltByClass[meta.order[1]][3], seed: 0, beta: DEF.beta, gamma: DEF.gamma, method: 'ans', data: null, req: 0 };
async function inspect() {
  const id = ++ins.req;
  try {
    const d = await post('/api/inspect', { anchor: ins.anchor, batch_seed: ins.seed, beta: ins.beta, gamma: ins.gamma });
    if (id !== ins.req) return;
    ins.data = d;
    drawInspect();
  } catch (e) {
    $('aFinding').textContent = 'Không tính được: ' + e.message;
  }
}
const bloom = createBloom($('bloom'), {
  ...ltSheet,
  onHover: (i, e) => {
    const d = ins.data, same = d.labels[i] === d.anchor.label;
    showTip(e, thumb('lt', d.ids[i], 84), el('strong', {}, cls[d.labels[i]] + (same ? ' (âm giả)' : '')),
      el('div', {}, `Giống neo ${num(d.sim[i], 2)}`), ...MK.map(k => el('div', {}, el('i', { style: `--c:${M[k].color}` }), `${M[k].name}: ${pct(d.share[k][i])} lực đẩy`)));
  },
  onLeave: hideTip,
});
const classBarsRedraw = mount($('aClassBars'), W => (ins.data ? groupedBars(W, {
  height: 300, groups: meta.order.map((c, r) => (W < 760 ? String(r + 1) : cls[c])),
  series: MK.map(k => ({ ...M[k], values: meta.order.map(c => ({ mean: ins.data.average[k][c], std: 0 })) })),
}) : el('span')));
$('aKey').replaceChildren(...MK.map(k => el('span', {}, el('i', { style: `--c:${M[k].color}` }), M[k].name)));
function drawInspect() {
  const d = ins.data, c = d.anchor.label, n = d.labels.filter(l => l === c).length;
  setThumb($('aThumb'), 'lt', d.anchor.id, 96);
  $('aName').textContent = cls[c];
  $('aInfo').textContent = `Lớp này có ${int(meta.counts[c])} ảnh, chiếm ${pct(d.anchor.true_share)}. Mật độ ước lượng ρ là ${pct(d.anchor.rho)}.`;
  const avg = Object.fromEntries(MK.map(k => [k, d.average[k][c]])), diff = avg.ans - avg.simclr;
  $('aFinding').textContent = Math.abs(diff) < 0.01 ? `Với lớp ${cls[c]}, ba cách đẩy nhầm gần như nhau`
    : `Với lớp ${cls[c]}, ANS-CL đẩy nhầm ảnh cùng lớp ${diff < 0 ? 'ít' : 'nhiều'} hơn SimCLR`;
  meters($('aMeters'), d.false_neg);
  $('aAvgTitle').textContent = `Trung bình ${int(meta.counts[c])} neo cùng lớp`;
  meters($('aAvg'), avg);
  $('aNote').textContent = `Phần lực đẩy rơi vào âm giả. Lô này có ${n} trên 255 mẫu âm cùng lớp với neo. Từng neo có thể khác xa mức trung bình. Nhãn chỉ dùng để chấm, mô hình không thấy nhãn.`;
  bloom.set(d);
  classBarsRedraw();
  drawNegs();
  [...$('aClass').children].forEach((b, i) => b.setAttribute('aria-pressed', String(meta.order[i] === c)));
}
function drawNegs() {
  const d = ins.data, p = d.share[ins.method];
  const order = d.ids.map((_, i) => i).sort((a, b) => p[b] - p[a]).slice(0, 24), top = p[order[0]];
  $('aNegsBy').textContent = M[ins.method].name;
  $('aNegs').style.setProperty('--c', M[ins.method].color);
  $('aNegs').replaceChildren(...order.map(i => {
    const fn = d.labels[i] === d.anchor.label;
    return el('li', { class: fn ? 'fn' : '' }, thumb('lt', d.ids[i], 100),
      el('div', { class: 'bar' }, el('i', { style: `width:${100 * p[i] / top}%` })),
      cls[d.labels[i]], el('br'), fn ? el('em', {}, 'âm giả, ') : null, pct(p[i]));
  }));
  fitNegs();
}
function fitNegs() {
  document.querySelectorAll('#aNegs .thumb').forEach(t => {
    if (t.clientWidth) t.firstChild.style.transform = `scale(${t.clientWidth / 28})`;
  });
}
function pickFrom(c) {
  const a = ltByClass[c];
  let i;
  do i = a[Math.floor(Math.random() * a.length)]; while (a.length > 1 && i === ins.anchor);
  ins.anchor = i;
  inspect();
}
let insTimer;
const inspectLater = () => { clearTimeout(insTimer); insTimer = setTimeout(inspect, 90); };
seg($('aMethod'), methodItems, 'ans', k => { ins.method = k; bloom.setMethod(k); if (ins.data) drawNegs(); });
$('aClass').append(...meta.order.map(c => el('button', { type: 'button', onclick: () => pickFrom(c) }, cls[c])));
$('aNext').onclick = () => pickFrom(meta.lt_labels[ins.anchor]);
$('aBatch').onclick = () => { ins.seed = (ins.seed + 1) % 10000; inspect(); };
$('aSliders').append(
  slider('aBeta', 'β, ưu tiên mẫu khó', ins, 'beta', 3, inspectLater),
  slider('aGamma', 'γ, ưu tiên vùng thưa', ins, 'gamma', 2, inspectLater));

/* ---------- Kết quả ---------- */
const GROUPS = [['acc', 'Cả 10 lớp'], ['many', 'Lớp đầu'], ['medium', 'Lớp giữa'], ['few', 'Lớp đuôi']];
const METRIC = {
  probe_balanced: ['Đầu tuyến tính, nhãn cân bằng', 'Đóng băng mạng, học một lớp tuyến tính trên 100 ảnh có nhãn mỗi lớp, đo trên 10.000 ảnh test. Phép đo này phản ánh chất lượng biểu diễn.'],
  probe_longtail: ['Đầu tuyến tính, nhãn đuôi dài', 'Đóng băng mạng, học lớp tuyến tính trên chính tập đuôi dài có nhãn, đo trên 10.000 ảnh test. Gần với thực tế, khi nhãn cũng mất cân bằng.'],
  knn: ['kNN', 'Không học thêm gì: gán lớp theo 10 ảnh gần nhất trong tập 100 ảnh mỗi lớp, đo trên 10.000 ảnh test.'],
};
const res = { metric: 'probe_balanced', s: setting, cm: 'ans' };
const val = (m, p) => res.s.methods[m][res.metric][p];
// Khoảng tin cậy 95% của chênh lệch theo cặp (phân phối t, n seed)
const T95 = [0, 12.71, 4.3, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26];
function interval(v) {
  const h = v.n > 1 ? (T95[v.n - 1] || 2.1) * v.std / Math.sqrt(v.n) : Infinity;
  return { lo: v.mean - h, hi: v.mean + h, sure: v.mean - h > 0 || v.mean + h < 0 };
}
const ciText = v => {
  const c = interval(v);
  return v.n > 1 ? `${signed(v.mean)} điểm (khoảng tin cậy 95%: ${signed(c.lo)} đến ${signed(c.hi)})` : `${signed(v.mean)} điểm`;
};
{
  const { ans, simclr } = setting.methods, a = ans.probe_balanced.acc, b = simclr.probe_balanced.acc, d = ans.probe_balanced.vs_simclr.acc;
  const word = t => el('small', {}, ` ${t} `);
  $('outA').append(pct(simclr.fn_last.mean, 0), word(ans.fn_last.mean < simclr.fn_last.mean ? 'xuống' : 'lên'), pct(ans.fn_last.mean, 0));
  $('outAText').textContent = `Phần lực đẩy rơi nhầm vào ảnh cùng lớp ở cuối huấn luyện, từ SimCLR sang ANS-CL, trung bình ${ans.seeds.length} seed.`;
  $('outB').textContent = pct(a.mean);
  $('outBText').textContent = `Độ chính xác của ANS-CL trên 10.000 ảnh test, so với ${pct(b.mean)} của SimCLR. `
    + (interval(d).sure ? 'Chênh lệch này lặp lại qua các seed.' : 'Chênh lệch này nằm trong dao động giữa các seed, chưa phải khác biệt rõ.');
}
const pm = v => [pct(v.mean), el('small', {}, ` ± ${num(100 * v.std)}`)];
const headRow = names => el('thead', {}, el('tr', {}, names.map(t => el('th', { scope: 'col' }, t))));

const barsRedraw = mount($('rBars'), W => groupedBars(W, {
  height: 340, groups: GROUPS.map(g => g[1]), series: MK.map(k => ({ ...M[k], values: GROUPS.map(([p]) => ({ mean: val(k, p).mean, std: 0 })) })),
}));
const diffRedraw = mount($('rDiff'), W => diffDots(W, {
  rows: GROUPS.map(g => g[1]),
  series: ['hcl', 'ans'].map(k => {
    const v = res.s.methods[k][res.metric].vs_simclr;
    return { ...M[k], diffs: GROUPS.map(([p]) => v[p].diffs), means: GROUPS.map(([p]) => v[p].mean) };
  }),
}));
const rankRedraw = mount($('rRank'), W => lineChart(W, {
  x: Array.from({ length: 10 }, (_, i) => i + 1), xName: 'Hạng lớp',
  series: MK.map(k => ({ ...M[k], values: res.s.methods[k][res.metric].by_rank })),
}));
const fnRedraw = mount($('rFn'), W => lineChart(W, {
  x: res.s.methods.ans.fn_share.map((_, i) => i + 1), xName: 'Epoch',
  series: MK.map(k => ({ ...M[k], values: res.s.methods[k].fn_share })),
}));
$('rKey').replaceChildren(...MK.map(k => el('span', {}, el('i', { style: `--c:${M[k].color}` }), M[k].name)));
$('rDiffKey').replaceChildren(...['hcl', 'ans'].map(k => el('span', {}, el('i', { style: `--c:${M[k].color}` }), M[k].name)));

function drawResults() {
  const v = res.s.methods.ans[res.metric].vs_simclr;
  const fv = res.s.methods.ans.fn_last.vs_simclr, clear = interval(v.acc).sure;
  $('rTitle').textContent = `ANS-CL ${!interval(fv).sure ? 'chưa giảm rõ phần đẩy nhầm' : fv.mean < 0 ? 'đẩy nhầm ít hơn SimCLR' : 'đẩy nhầm nhiều hơn SimCLR'}, `
    + (clear ? `độ chính xác ${v.acc.mean > 0 ? 'cao' : 'thấp'} hơn` : 'độ chính xác chưa khác biệt rõ');
  meters($('rFnBars'), Object.fromEntries(MK.map(k => [k, res.s.methods[k].fn_last.mean])));
  meters($('rAccBars'), Object.fromEntries(MK.map(k => [k, val(k, 'acc').mean])), 1);
  $('rAccNote').textContent = `${METRIC[res.metric][0]}, trung bình ${v.acc.n} seed`;
  $('rText').textContent = `Phần đẩy nhầm thay đổi ${ciText(fv)}. Về độ chính xác, so theo cặp trên ${v.acc.n} seed, ANS-CL lệch ${ciText(v.acc)} tính trên cả 10 lớp, và ${ciText(v.few)} ở lớp đuôi. ANS-CL cao hơn ở ${v.acc.wins} trên ${v.acc.n} seed. Mỗi seed đổi cả cách chia dữ liệu lẫn lớp nào nằm ở đuôi.`;
  const fn = k => pct(res.s.methods[k].fn_share.at(-1), 0);
  $('rFnNote').textContent = `Ở epoch cuối: SimCLR ${fn('simclr')}, HCL ${fn('hcl')}, ANS-CL ${fn('ans')}. Thấp hơn là ít đẩy nhầm ảnh cùng lớp hơn.`;
  $('rMetricNote').textContent = METRIC[res.metric][1];
  barsRedraw();
  diffRedraw();
  rankRedraw();
  fnRedraw();
  const best = p => Math.max(...MK.map(k => val(k, p).mean)), minGap = Math.min(...MK.map(k => val(k, 'gap').mean));
  $('rTable').replaceChildren(headRow(['Phương pháp', ...GROUPS.map(g => g[1]), 'Độ lệch giữa các nhóm']),
    el('tbody', {}, MK.map(k => el('tr', {}, el('td', {}, M[k].name),
      GROUPS.map(([p]) => el('td', { class: val(k, p).mean === best(p) ? 'best' : '' }, pm(val(k, p)))),
      el('td', { class: val(k, 'gap').mean === minGap ? 'best' : '' }, num(100 * val(k, 'gap').mean))))));
  const a = res.s.methods.ans;
  $('rTableNote').textContent = `Trung bình ± độ lệch chuẩn qua ${a.seeds.length} seed, ${a.epochs} epoch, tỉ số mất cân bằng ${res.s.ir}. Số đậm là tốt nhất trong cột.`;
  const ab = Object.keys(res.s.methods).filter(k => k.startsWith('ans_'));
  $('ablation').hidden = !ab.length;
  if (ab.length) {
    const full = a[res.metric];
    const clear = ab.filter(k => {
      const d = res.s.methods[k][res.metric].vs_simclr.acc.diffs.map((x, i) => x - full.vs_simclr.acc.diffs[i]);
      const mean = d.reduce((x, y) => x + y, 0) / d.length;
      const std = Math.sqrt(d.reduce((x, y) => x + (y - mean) ** 2, 0) / Math.max(1, d.length - 1));
      return interval({ mean, std, n: d.length }).sure;
    });
    $('rAbNote').textContent = clear.length
      ? `Khác rõ rệt so với bản đầy đủ trên cả 10 lớp (khoảng tin cậy 95%): ${clear.map(k => results.labels[k].toLowerCase()).join(', ')}.`
      : 'Trên cả 10 lớp, chưa biến thể nào khác rõ rệt so với bản đầy đủ (khoảng tin cậy 95% đều chứa 0).';
    $('rAblation').replaceChildren(headRow(['Biến thể', ...GROUPS.map(g => g[1]), 'So với đầy đủ, 10 lớp', 'So với đầy đủ, lớp đuôi', 'Đẩy nhầm']),
      el('tbody', {}, ['ans', ...ab].map(k => {
        const e = res.s.methods[k][res.metric];
        return el('tr', {}, el('td', {}, k === 'ans' ? 'ANS-CL đầy đủ' : results.labels[k]),
          GROUPS.map(([p]) => el('td', {}, pm(e[p]))),
          ['acc', 'few'].map(p => el('td', {}, k === 'ans' ? '' : signed(e[p].mean - full[p].mean))),
          el('td', {}, pct(res.s.methods[k].fn_share.at(-1), 0)));
      })));
  }
  drawCm();
}
function drawCm() {
  const cm = setting.methods[res.cm].confusion, o = meta.order;
  $('rCm').replaceChildren(
    el('thead', {}, el('tr', {}, el('th'), o.map(c => el('th', { scope: 'col' }, cls[c])))),
    el('tbody', {}, o.map((c, r) => el('tr', {}, el('th', { scope: 'row' }, `${cls[c]} (${int(counts[r])})`), o.map(p => {
      const v = cm[c][p] / cm[c].reduce((a, b) => a + b, 0);
      return el('td', {
        style: `background:color-mix(in oklab, var(--night) ${Math.round(100 * v ** 0.6)}%, #fff);color:${v > 0.35 ? '#fff' : 'var(--ink)'}`,
        title: `${cls[c]} đoán thành ${cls[p]}: ${cm[c][p]} ảnh`,
      }, cm[c][p] ? String(cm[c][p]) : '');
    })))));
}
seg($('rMetric'), Object.entries(METRIC).map(([k, v]) => [k, v[0]]), res.metric, k => { res.metric = k; drawResults(); });
if (results.settings.length > 1) {
  seg($('rIr'), results.settings.map(s => [s, `Tỉ số ${s.ir} : 1`]), res.s, s => { res.s = s; drawResults(); });
} else $('rIr').remove();
seg($('rCmMethod'), methodItems, 'ans', k => { res.cm = k; drawCm(); });

/* ---------- Dự đoán ---------- */
let predReq = 0;
async function predict(form, pressed) {
  const id = ++predReq;
  document.querySelectorAll('#gallery button').forEach(b => b.setAttribute('aria-pressed', String(b === pressed)));
  try {
    const d = await getJSON('/api/predict', { method: 'POST', body: form });
    if (id === predReq) drawPredict(d);
  } catch (e) {
    if (id !== predReq) return;
    $('verdict').replaceChildren(el('div', { class: 'notice bad' }, e.message));
    $('probs').replaceChildren();
    $('probsBand').hidden = true;
  }
}
function drawPredict(d) {
  const a = d.methods.ans, best = a.prob.indexOf(Math.max(...a.prob));
  const truth = d.label == null ? 'Ảnh tải lên không có lớp thật để đối chiếu.'
    : d.label === best ? 'Đúng với lớp thật.' : `Sai, lớp thật là ${cls[d.label]}.`;
  $('probsBand').hidden = false;
  $('verdict').replaceChildren(
    el('div', { class: 'guess' }, el('img', { src: d.image, alt: 'Ảnh sau khi đưa về 28×28' }),
      el('p', {}, 'ANS-CL cho rằng đây là'), el('strong', {}, cls[best]),
      el('p', { class: 'verd' }, `Xác suất ${pct(a.prob[best])}. ${truth}`)),
    el('div', { class: 'like' }, el('h3', {}, 'Ảnh huấn luyện giống nhất theo ANS-CL'),
      el('p', { class: 'small mute' }, 'Tìm bằng đặc trưng tự học, không dùng nhãn.'),
      el('div', { class: 'near' }, a.neighbors.map((n, i) => {
        const t = thumb('lt', n, 64, 'span', { style: 'width:64px;height:64px' });
        t.addEventListener('pointermove', e => showTip(e, el('strong', {}, cls[meta.lt_labels[n]]), el('div', {}, `Độ giống ${num(a.similarity[i], 2)}`)));
        t.addEventListener('pointerleave', hideTip);
        return t;
      }))));
  $('probs').replaceChildren(...MK.map(k => {
    const top = d.methods[k].prob.map((v, i) => [v, i]).sort((x, y) => y[0] - x[0]).slice(0, 4);
    return el('div', { style: `--c:${M[k].color}` }, el('h3', { class: 'key' }, el('span', {}, el('i'), M[k].name)),
      top.map(([v, i]) => el('div', { class: 'prob' }, el('span', {}, cls[i]), el('b', {}, pct(v, 0)),
        el('span', { class: 'track' }, el('i', { style: `width:${100 * v}%` })))));
  }));
}
function gallery() {
  const picks = meta.order.flatMap(c => {
    const a = meta.test_labels.flatMap((l, i) => (l === c ? [i] : []));
    return [0, 1].map(() => a.splice(Math.floor(Math.random() * a.length), 1)[0]);
  });
  const go = (i, b) => {
    const f = new FormData();
    f.append('test_index', meta.test_idx[i]);
    predict(f, b);
  };
  $('gallery').replaceChildren(...picks.map(i => {
    const b = thumb('test', i, 56, 'button', { type: 'button', 'aria-label': 'Ảnh test lớp ' + cls[meta.test_labels[i]] });
    b.onclick = () => go(i, b);
    return b;
  }));
  go(picks[0], $('gallery').children[0]);
}
function upload(file) {
  if (!file) return;
  const f = new FormData();
  f.append('file', file);
  predict(f);
}
$('shuffle').onclick = gallery;
$('file').onchange = e => { upload(e.target.files[0]); e.target.value = ''; };
for (const t of ['dragover', 'dragleave', 'drop']) {
  $('drop').addEventListener(t, e => {
    e.preventDefault();
    $('drop').classList.toggle('over', t === 'dragover');
    if (t === 'drop') upload(e.dataTransfer.files[0]);
  });
}

/* ---------- Huấn luyện trực tiếp ---------- */
const TL = {
  many: ['Lớp đầu', 'var(--g-many)'], medium: ['Lớp giữa', 'var(--g-medium)'],
  few: ['Lớp đuôi', 'var(--g-few)'], knn: ['Cả 10 lớp', 'var(--ans)'],
};
// Trước lượt đầu tiên: 400 ảnh test xếp ngẫu nhiên, vì chưa có mô hình nào học
const idle = (() => {
  let s = 11;
  const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
  return { points: Array.from({ length: 400 }, () => { const r = Math.sqrt(rnd()), a = rnd() * 6.283; return [r * Math.cos(a), r * Math.sin(a)]; }), point_labels: meta.test_labels.slice(0, 400), sheet: testSheet };
})();
const tr = { sheetId: null, sheet: null, job: null, cls: meta.order[0], runs: [], polling: false, shown: 0 };
$('tKey').replaceChildren(...Object.values(TL).map(([n, c]) => el('span', {}, el('i', { style: `--c:${c}` }), n)));
const accRedraw = mount($('tAcc'), W => {
  const ep = tr.job?.epochs || [];
  if (!ep.length) return el('p', { class: 'mute', style: 'padding:60px 0' }, 'Bấm Bắt đầu để xem đường học sau mỗi epoch.');
  return lineChart(W, {
    x: ep.map(e => e.epoch), xName: 'Epoch', domain: [0, 1],
    series: Object.entries(TL).map(([k, [name, color]]) => ({ name, color, width: k === 'knn' ? 3 : 2, values: ep.map(e => e[k]) })),
  });
});
const cloudTween = tween(xy => {
  const c = $('cloud');
  if (!c.clientWidth) return;
  const [g, w, h] = fit(c), now = cloudNow(), s = Math.max(20, w / 21);
  for (const hot of [false, true]) {
    now.point_labels.forEach((l, i) => {
      if ((l === tr.cls) !== hot) return;
      g.globalAlpha = hot ? 1 : 0.5;
      stamp(g, hot ? now.sheet.hot : now.sheet.base, now.sheet.cols, i, w / 2 + xy[2 * i] * (w - s) * 0.49, h / 2 + xy[2 * i + 1] * (h - s) * 0.49, s * (hot ? 1.2 : 1));
    });
  }
});
const cloudNow = () => (tr.job?.points && tr.sheetId === tr.job.id ? { ...tr.job, sheet: tr.sheet } : idle);
function drawCloud() {
  const now = cloudNow(), n = tr.job?.epochs?.length;
  $('cloudNote').textContent = now === idle ? 'Chưa học gì nên 400 ảnh đang xếp ngẫu nhiên. Bấm Bắt đầu để xem chúng tách thành cụm.'
    : `${now.points.length} ảnh kiểm định sau epoch ${n}. Ảnh nằm gần nhau là ảnh mô hình cho là giống nhau (PCA, 2 chiều).`;
  cloudTween(now.points.flat());
}
async function loadCloudSheet() {
  const id = tr.job?.id;
  if (!tr.job?.points || tr.sheetId === id) return;
  const img = await loadImage('/api/train/sheet?id=' + id);
  tr.sheet = { base: tint(img, '#fff'), hot: tint(img, SAME), cols: 20 };
  tr.sheetId = id;
}
seg($('tClass'), meta.order.map(c => [c, cls[c]]), tr.cls, c => { tr.cls = c; drawCloud(); });
function drawRuns() {
  const rows = tr.runs.map(r => el('tr', {}, el('td', {}, M[r.method].name),
    [num(r.ir, 0), r.epoch, r.seed, pct(r.knn), pct(r.few)].map(t => el('td', {}, String(t)))));
  $('tRuns').replaceChildren(headRow(['Phương pháp', 'Tỉ số', 'Epoch', 'Seed', 'Cả 10 lớp', 'Lớp đuôi']),
    el('tbody', {}, rows.length ? rows : el('tr', {}, el('td', { colspan: '6', class: 'mute', style: 'white-space:normal' },
      'Chưa có lượt nào. Chạy cùng seed với hai phương pháp để so sánh.'))));
}
function drawJob() {
  const j = tr.job, run = j?.state === 'running', n = j?.epochs?.length || 0, all = j?.config?.epochs || 0;
  $('tStart').disabled = run;
  $('tStop').disabled = !run;
  $('tBar').style.width = all ? 100 * n / all + '%' : '0';
  $('tBar').parentElement.setAttribute('aria-valuenow', String(all ? Math.round(100 * n / all) : 0));
  if (all) {
    const last = j.epochs[n - 1], name = M[j.config.method].name;
    const state = j.state === 'error' ? `Lỗi khi huấn luyện: ${j.error}`
      : run ? `${name}: xong ${n} trên ${all} epoch` + (j.total ? `, ${int(j.total)} ảnh` : '')
      : `${name}: ${j.state === 'stopped' ? 'đã dừng sau' : 'hoàn thành'} ${n} epoch`;
    $('tStatus').textContent = state + (last && j.state !== 'error' ? `. Mất mát ${num(last.loss, 3)}.` : '.');
  }
  drawCloud();
  accRedraw();
}
async function poll() {
  if (tr.polling) return;
  tr.polling = true;
  try {
    for (;;) {
      tr.job = await getJSON('/api/train');
      await loadCloudSheet();
      drawJob();
      if (tr.job.state !== 'running') break;
      await new Promise(r => setTimeout(r, 700));
    }
    const j = tr.job, e = j.epochs.at(-1);
    if (e && tr.shown !== j.id) {
      tr.shown = j.id;
      tr.runs.unshift({ method: j.config.method, ir: j.config.imbalance, seed: j.config.seed, ...e });
      drawRuns();
    }
  } catch {
    $('tStatus').textContent = 'Mất kết nối với máy chủ. Kiểm tra cửa sổ đang chạy server.py.';
    $('tStart').disabled = false;
  }
  tr.polling = false;
}
$('trainForm').addEventListener('submit', async e => {
  e.preventDefault();
  try {
    await post('/api/train', {
      method: $('tMethod').value, epochs: +$('tEpochs').value, imbalance: +$('tIr').value,
      n_max: +$('tMax').value, seed: +$('tSeed').value,
    });
    poll();
  } catch (err) {
    $('tStatus').textContent = err.message;
  }
});
$('tStop').onclick = async () => {
  await getJSON('/api/train', { method: 'DELETE' });
  $('tStop').disabled = true;
};
drawRuns();

/* ---------- Chuyển phần ---------- */
const onShow = {
  'tong-quan': () => { globe.resize(); drawPile(); },
  'phuong-phap': () => { ring.redraw(); drawCircle(); },
  'soi-mau-am': () => (ins.data ? drawInspect() : inspect()),
  'ket-qua': drawResults,
  'du-doan': () => { if (!$('gallery').children.length) gallery(); },
  'huan-luyen': () => { drawCloud(); poll(); },
};
function route() {
  const key = location.hash.slice(1) in onShow ? location.hash.slice(1) : 'tong-quan';
  document.querySelectorAll('[data-view]').forEach(v => { v.hidden = v.dataset.view !== key; });
  document.querySelectorAll('.top nav a').forEach(a => {
    if (a.hash === '#' + key) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  });
  const nav = document.querySelector('.top nav'), on = nav.querySelector('[aria-current]');
  nav.scrollLeft = on.offsetLeft - nav.offsetLeft - nav.clientWidth / 2 + on.clientWidth / 2;
  hideTip();
  scrollTo(0, 0);
  onShow[key]();
}
addEventListener('hashchange', () => { document.body.classList.add('moved'); route(); });
let sizeTimer;
addEventListener('resize', () => {
  clearTimeout(sizeTimer);
  sizeTimer = setTimeout(() => { globe.resize(); drawPile(); ring.redraw(); bloom.redraw(); drawCloud(); fitNegs(); }, 120);
});
route();
document.fonts?.ready.then(() => { drawPile(); ring.redraw(); });
