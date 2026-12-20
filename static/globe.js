// Quả cầu 600 ảnh: mỗi ảnh nằm trên mặt cầu đơn vị theo đặc trưng mô hình học được. Vẽ bằng canvas 2D.
const ease = k => 1 - (1 - k) ** 3;
const wrap = a => Math.atan2(Math.sin(a), Math.cos(a));

// o: { base, hot: ảnh ghép đã nhuộm màu, cols, labels, maps: {sphere, flat}, start, onHover(i, event), onLeave() }
export function createGlobe(canvas, o) {
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const N = o.labels.length, g = canvas.getContext('2d');
  const st = {
    yaw: 0.6, pitch: 0.25, vYaw: 0, flat: 0, flatTo: 0, cls: null, dim: 0, focus: null,
    spin: !still, hover: false, drag: null, k: 1, t: 0, shown: false,
  };
  let W = 0, H = 0, R = 1, dpr = 1, raf = 0, last = 0;
  let from = null, to = { b: o.maps.sphere[o.start], f: o.maps.flat[o.start] };
  const now = { b: to.b.map(p => [...p]), f: to.f.map(p => [...p]) };
  const item = Array.from({ length: N }, (_, i) => ({ i, x: 0, y: 0, z: 0, s: 0 }));

  // Mở đầu bằng mặt cầu có nhiều ảnh nhất
  {
    const fill = a => now.b.reduce((t, [x, , z]) => t + Math.max(0, z * Math.cos(a) - x * Math.sin(a)) ** 3, 0);
    const turns = Array.from({ length: 36 }, (_, i) => i * Math.PI / 18);
    st.yaw = turns.reduce((a, b) => (fill(b) > fill(a) ? b : a));
  }

  function project() {
    const cy = Math.cos(st.yaw), sy = Math.sin(st.yaw), cp = Math.cos(st.pitch), sp = Math.sin(st.pitch);
    const m = st.flat, side = Math.max(15, W / 27), D = 3.4;
    for (const q of item) {
      const [x, y, z] = now.b[q.i], x1 = x * cy + z * sy, z1 = z * cy - x * sy;
      const y2 = y * cp - z1 * sp, z2 = y * sp + z1 * cp, per = D / (D - z2);
      const s = R * 0.152 * per, [u, v] = now.f[q.i];
      // Ảnh dán theo mặt tiếp tuyến của cầu nên hẹp dần về phía rìa, nhưng luôn đứng thẳng
      const r = Math.hypot(x1, z2) || 1e-3;
      q.a = z2 / r + (1 - z2 / r) * m;
      q.c = (-x1 * y2 / r) * (1 - m);
      q.d = r + (1 - r) * m;
      q.z = z2;
      q.s = s + (side - s) * m;
      q.x = (W / 2 + R * x1 * per) * (1 - m) + (side / 2 + u * (W - side)) * m;
      q.y = (H / 2 + R * y2 * per) * (1 - m) + (side / 2 + v * (H - side)) * m;
    }
    item.sort((a, b) => a.z - b.z);
  }

  function net(alpha) {
    const cy = Math.cos(st.yaw), sy = Math.sin(st.yaw), cp = Math.cos(st.pitch), sp = Math.sin(st.pitch), D = 3.4;
    const line = at => {
      g.beginPath();
      for (let k = 0; k <= 60; k++) {
        const [x, y, z] = at(k / 60 * Math.PI * 2), x1 = x * cy + z * sy, z1 = z * cy - x * sy;
        const y2 = y * cp - z1 * sp, per = D / (D - y * sp - z1 * cp);
        g.lineTo(W / 2 + R * x1 * per, H / 2 + R * y2 * per);
      }
      g.stroke();
    };
    g.globalAlpha = alpha;
    g.strokeStyle = '#a9c8ff';
    g.lineWidth = 1;
    for (const lat of [-0.9, -0.45, 0, 0.45, 0.9]) {
      const r = Math.cos(lat), h = Math.sin(lat);
      line(a => [r * Math.cos(a), h, r * Math.sin(a)]);
    }
    for (let j = 0; j < 4; j++) {
      const b = j * Math.PI / 4;
      line(a => [Math.cos(a) * Math.cos(b), Math.sin(a), Math.cos(a) * Math.sin(b)]);
    }
  }

  function draw() {
    g.clearRect(0, 0, W, H);
    const round = 1 - st.flat;
    if (round > 0.01) {
      const glow = g.createRadialGradient(W / 2 - R * 0.35, H / 2 - R * 0.4, R * 0.1, W / 2, H / 2, R * 1.06);
      glow.addColorStop(0, 'rgb(150 195 255 / .42)');
      glow.addColorStop(0.7, 'rgb(90 145 240 / .16)');
      glow.addColorStop(1, 'rgb(90 145 240 / .03)');
      g.globalAlpha = round;
      g.fillStyle = glow;
      g.beginPath();
      g.arc(W / 2, H / 2, R * 1.05, 0, 7);
      g.fill();
      net(0.2 * round);
    }
    project();
    for (const q of item) {
      const same = st.cls != null && o.labels[q.i] === st.cls;
      const deep = (q.z + 1) / 2, a = 0.07 + 0.93 * deep ** 2.2;
      const alpha = (a + (0.95 - a) * st.flat) * (same ? 1 : 1 - 0.8 * st.dim);
      g.globalAlpha = same ? Math.max(alpha, 0.25) : alpha;
      const s = q.s * (same ? 1 + 0.18 * st.dim : 1), c = (q.i % o.cols) * 28, r = Math.floor(q.i / o.cols) * 28;
      g.setTransform(q.a * dpr, 0, q.c * dpr, q.d * dpr, q.x * dpr, q.y * dpr);
      g.drawImage(same ? o.hot : o.base, c, r, 28, 28, -s / 2, -s / 2, s, s);
    }
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.globalAlpha = 1;
  }

  function step(dt) {
    let busy = false;
    if (st.k < 1) {
      st.k = still ? 1 : Math.min(1, st.k + dt / 1.1);
      const e = ease(st.k);
      for (let i = 0; i < N; i++) {
        const a = from.b[i], b = to.b[i], p = now.b[i];
        for (let d = 0; d < 3; d++) p[d] = a[d] + (b[d] - a[d]) * e;
        const n = Math.hypot(...p) || 1;
        for (let d = 0; d < 3; d++) p[d] /= n;
        for (let d = 0; d < 2; d++) now.f[i][d] = from.f[i][d] + (to.f[i][d] - from.f[i][d]) * e;
      }
      busy = true;
    }
    const go = (key, target, speed) => {
      const d = target - st[key];
      if (Math.abs(d) < 1e-3) { st[key] = target; return; }
      st[key] += still ? d : d * (1 - Math.exp(-dt * speed));
      busy = true;
    };
    go('flat', st.flatTo, 5);
    go('dim', st.cls == null ? 0 : 1, 7);
    if (!st.drag && st.flatTo === 0) {
      if (st.focus) {
        st.t += dt;
        const sway = st.spin ? 0.22 * Math.sin(st.t * 0.5) : 0, d = wrap(st.focus.yaw + sway - st.yaw);
        const pull = still ? 1 : 1 - Math.exp(-dt * 4);
        st.yaw += d * pull;
        st.pitch += (st.focus.pitch - st.pitch) * pull;
        busy ||= Math.abs(d) > 2e-3 || st.spin;
      } else if (Math.abs(st.vYaw) > 0.02) {
        st.yaw += st.vYaw * dt;
        st.vYaw *= Math.exp(-dt * 2.2);
        busy = true;
      } else if (st.spin && !st.hover) {
        st.yaw += 0.14 * dt;
        st.pitch += (0.25 - st.pitch) * (1 - Math.exp(-dt));
        busy = true;
      }
    }
    return busy || !!st.drag;
  }

  function frame(t) {
    raf = 0;
    const dt = Math.min(0.05, (t - last) / 1000 || 0.016);
    // Tự xoay chỉ cần khoảng 30 hình/giây, để dành CPU cho lúc tương tác
    if (dt < 0.028 && st.k === 1 && !st.drag && st.flat === st.flatTo) { raf = requestAnimationFrame(frame); return; }
    last = t;
    const busy = step(dt);
    draw();
    if (busy && st.shown && !document.hidden) raf = requestAnimationFrame(frame);
  }
  const wake = () => {
    if (raf || !st.shown) return;
    last = performance.now();
    raf = requestAnimationFrame(frame);
  };

  function resize() {
    if (!canvas.clientWidth) return;
    dpr = Math.min(2, devicePixelRatio || 1);
    W = canvas.clientWidth;
    H = canvas.clientHeight;
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.imageSmoothingQuality = 'high';
    R = Math.min(W, H) * 0.43;
    draw();
    wake();
  }

  function nearest(e) {
    const b = canvas.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top;
    for (let k = item.length - 1; k >= 0; k--) {
      const q = item[k];
      if (st.flat < 0.5 && q.z < 0.15) break;
      if (Math.abs(q.x - x) < q.s * 0.45 && Math.abs(q.y - y) < q.s * 0.45) return q.i;
    }
    return -1;
  }
  canvas.addEventListener('pointerdown', e => {
    if (st.flatTo || e.button) return;
    st.drag = { x: e.clientX, y: e.clientY, t: performance.now() };
    st.focus = null;
    st.vYaw = 0;
    canvas.setPointerCapture(e.pointerId);
    o.onLeave();
    wake();
  });
  canvas.addEventListener('pointermove', e => {
    if (st.drag) {
      const t = performance.now(), dx = (e.clientX - st.drag.x) / R, dy = (e.clientY - st.drag.y) / R;
      st.yaw += dx;
      st.pitch = Math.max(-1.4, Math.min(1.4, st.pitch - dy));
      st.vYaw = 0.6 * st.vYaw + 0.4 * dx / Math.max(0.008, (t - st.drag.t) / 1000);
      st.drag = { x: e.clientX, y: e.clientY, t };
      return;
    }
    if (e.pointerType === 'mouse') st.hover = true;
    const i = nearest(e);
    if (i < 0) o.onLeave(); else o.onHover(i, e);
  });
  const release = () => {
    if (!st.drag) return;
    if (performance.now() - st.drag.t > 80) st.vYaw = 0;
    st.vYaw = Math.max(-4, Math.min(4, st.vYaw));
    st.drag = null;
    wake();
  };
  canvas.addEventListener('pointerup', release);
  canvas.addEventListener('pointercancel', release);
  canvas.addEventListener('pointerleave', () => { st.hover = false; o.onLeave(); wake(); });
  canvas.addEventListener('keydown', e => {
    const d = { ArrowLeft: [-0.2, 0], ArrowRight: [0.2, 0], ArrowUp: [0, 0.2], ArrowDown: [0, -0.2] }[e.key];
    if (!d || st.flatTo) return;
    e.preventDefault();
    st.focus = null;
    st.yaw += d[0];
    st.pitch = Math.max(-1.4, Math.min(1.4, st.pitch + d[1]));
    draw();
    wake();
  });
  new IntersectionObserver(([e]) => { st.shown = e.isIntersecting; wake(); }).observe(canvas);
  document.addEventListener('visibilitychange', wake);

  function aim() {
    if (st.cls == null) { st.focus = null; return; }
    const c = [0, 0, 0];
    to.b.forEach((p, i) => { if (o.labels[i] === st.cls) p.forEach((v, d) => { c[d] += v; }); });
    st.focus = { yaw: Math.atan2(-c[0], c[2]), pitch: Math.atan2(c[1], Math.hypot(c[0], c[2])) };
    st.t = 0;
  }
  return {
    resize,
    setModel(k) {
      from = { b: now.b.map(p => [...p]), f: now.f.map(p => [...p]) };
      to = { b: o.maps.sphere[k], f: o.maps.flat[k] };
      st.k = 0;
      aim();
      wake();
    },
    setClass(c) { st.cls = c; aim(); wake(); },
    setFlat(v) { st.flatTo = v ? 1 : 0; st.vYaw = 0; wake(); },
    setSpin(v) { st.spin = v; wake(); },
    get spin() { return st.spin; },
  };
}
