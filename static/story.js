// Sáu hình minh họa ghép từ ảnh Fashion-MNIST thật.
import { svg } from './charts.js';

const BLUE = '#7fb0ff', SAME = '#ff7d9c';
const txt = (x, y, t, a = {}) => Object.assign(svg('text', { x, y, 'text-anchor': 'middle', ...a }), { textContent: t });
const ring = (x, y, r, a = {}) => svg('circle', { cx: x, cy: y, r, fill: 'none', stroke: BLUE, 'stroke-width': 1.5, ...a });

// Cắt một ảnh 28×28 ra khỏi ảnh ghép rồi phóng mượt, để viền không dính ảnh bên cạnh
function crop(sheet, i, cols) {
  const one = document.createElement('canvas'), big = document.createElement('canvas');
  one.width = one.height = 28;
  one.getContext('2d').drawImage(sheet, (i % cols) * 28, Math.floor(i / cols) * 28, 28, 28, 0, 0, 28, 28);
  big.width = big.height = 168;
  const g = big.getContext('2d');
  g.imageSmoothingQuality = 'high';
  g.drawImage(one, 0, 0, 168, 168);
  return big.toDataURL();
}

// sheets: { views, test, testHot, testInk }, mỗi giá trị là canvas ảnh ghép đã nhuộm màu
export function stories(sheets, cols) {
  const seen = {};
  const pic = (sheet, i, x, y, s, a = {}) => svg('image', {
    href: seen[sheet + i] ||= crop(sheets[sheet], i, cols), x: x - s / 2, y: y - s / 2, width: s, height: s, ...a,
  });
  const arrow = (x1, y1, x2, y2, color = '#fff', w = 2.5) => {
    const a = Math.atan2(y2 - y1, x2 - x1), p = (d, t) => `${x2 + d * Math.cos(a + t)},${y2 + d * Math.sin(a + t)}`;
    return svg('path', { d: `M${x1},${y1}L${x2},${y2}M${p(9, 2.55)}L${x2},${y2}L${p(9, -2.55)}`, stroke: color, 'stroke-width': w, fill: 'none', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' });
  };
  const scene = (label, ...kids) => svg('svg', { viewBox: '0 0 360 250', role: 'img', 'aria-label': label }, ...kids.flat(2));
  const spoke = (cx, cy, deg, r0, r1) => {
    const a = deg * Math.PI / 180;
    return [cx + r0 * Math.cos(a), cy + r0 * Math.sin(a), cx + r1 * Math.cos(a), cy + r1 * Math.sin(a)];
  };

  const views = scene('Một chiếc áo được biến thành hai góc nhìn khác nhau',
    pic('views', 12, 92, 125, 128), arrow(164, 104, 218, 78), arrow(164, 146, 218, 172),
    pic('views', 13, 282, 66, 100), pic('views', 14, 282, 184, 100));

  const pull = scene('Hai góc nhìn của cùng một ảnh được kéo lại gần nhau',
    ring(180, 125, 104), pic('views', 13, 82, 125, 92), pic('views', 14, 278, 125, 92), arrow(134, 125, 168, 125), arrow(226, 125, 192, 125));

  const out = [[-150, 89], [-92, 172], [-30, 13], [28, 67], [88, 110], [150, 138]];
  const push = scene('Mọi ảnh khác bị đẩy ra xa, kể cả một chiếc giày cùng loại',
    svg('circle', { cx: 180, cy: 125, r: 37, fill: '#fff' }), pic('testInk', 80, 180, 125, 54),
    out.flatMap(([deg, i]) => {
      const same = i === 13, [x1, y1, x2, y2] = spoke(180, 125, deg, 45, 62), k = deg * Math.PI / 180;
      return [arrow(x1, y1, x2, y2, same ? SAME : '#fff'), pic(same ? 'testHot' : 'test', i, 180 + 118 * Math.cos(k), 125 + 93 * Math.sin(k), 50)];
    }));

  const shoes = [4, 13, 19, 28, 96, 102, 112, 54, 116, 95, 73, 123];
  const density = scene('Giày nằm ở vùng đông, túi xách nằm ở vùng thưa',
    ring(122, 125, 98, { 'stroke-dasharray': '3 6' }), ring(298, 125, 46, { 'stroke-dasharray': '3 6' }),
    shoes.map((i, n) => { const r = 24 * Math.sqrt(n + 0.6), a = n * 2.4; return pic('test', i, 122 + r * Math.cos(a), 125 + r * Math.sin(a), 46); }),
    pic('test', 67, 298, 125, 54));

  const filter = scene('Những chiếc giày giống neo được giảm lực đẩy, ảnh khác loại vẫn bị đẩy',
    svg('circle', { cx: 180, cy: 125, r: 37, fill: '#fff' }), pic('testInk', 80, 180, 125, 54),
    [[-52, 13], [0, 96], [52, 102]].flatMap(([deg, i]) => {
      const k = deg * Math.PI / 180, [x1, y1, x2, y2] = spoke(180, 125, deg, 46, 60);
      return [svg('path', { d: `M${x1},${y1}L${x2},${y2}`, stroke: SAME, 'stroke-width': 1.5, 'stroke-dasharray': '2 4' }),
        pic('testHot', i, 180 + 102 * Math.cos(k), 125 + 92 * Math.sin(k), 56, { opacity: 0.6 })];
    }),
    [[128, 89], [180, 172], [232, 110]].flatMap(([deg, i]) => {
      const k = deg * Math.PI / 180;
      return [arrow(...spoke(180, 125, deg, 46, 72), '#fff', 4), pic('test', i, 180 + 118 * Math.cos(k), 125 + 92 * Math.sin(k), 60)];
    }));

  const rare = scene('Chiếc túi ở vùng thưa được nhân trọng số lớn hơn những chiếc giày ở vùng đông',
    [4, 19, 28, 112, 54, 116, 95, 123, 96].map((i, n) => pic('test', i, 46 + (n % 3) * 46, 79 + Math.floor(n / 3) * 46, 36, { opacity: 0.75 })),
    svg('path', { d: 'M180,60V190', stroke: BLUE, 'stroke-width': 1.5, 'stroke-dasharray': '3 6' }),
    ring(272, 125, 74), pic('test', 67, 272, 122, 112));

  return { views, pull, push, density, filter, rare };
}
