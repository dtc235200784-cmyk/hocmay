// Bản JavaScript của adaptive_weights trong anscl/losses.py, dùng cho hình minh họa 2D.
export function pushShare(method, sims, rhoAnchor, rhoNeg, { tau, beta, gamma, fn_scale = 1.5, fn_power = 1, soft = 0.05 }) {
  const n = sims.length;
  const sorted = [...sims].sort((a, b) => b - a);
  const mean = rhoNeg.reduce((a, b) => a + b, 0) / n;
  const frac = Math.min(0.5, fn_scale * rhoAnchor * (rhoAnchor / mean) ** fn_power);
  const thr = sorted[Math.min(n - 1, Math.floor(frac * n))];
  const force = sims.map((s, j) => {
    let w = 1;
    if (method !== 'simclr') w = Math.exp(beta * s / tau);
    if (method === 'ans') w *= rhoNeg[j] ** -gamma / (1 + Math.exp((s - thr) / soft));
    return w * Math.exp(s / tau);
  });
  const total = force.reduce((a, b) => a + b, 0);
  return force.map(f => f / total);
}
