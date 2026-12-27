// Pitch space is 120 x 80, attacking left -> right. On narrow screens the pitch
// turns 90 degrees and attacks upward, so everything goes through `project`.
export const PAD = 4;
export const viewBox = (vertical) =>
  vertical ? [-PAD, -PAD, 80 + PAD * 2, 120 + PAD * 2] : [-PAD, -PAD, 120 + PAD * 2, 80 + PAD * 2];
export const project = (x, y, vertical) => (vertical ? [y, 120 - x] : [x, y]);

export function projectRect(z, vertical) {
  const [ax, ay] = project(z.x0, z.y0, vertical);
  const [bx, by] = project(z.x1, z.y1, vertical);
  return { x: Math.min(ax, bx), y: Math.min(ay, by), width: Math.abs(bx - ax), height: Math.abs(by - ay) };
}

const STOPS = [[128, 188, 240], [34, 211, 238], [251, 191, 36], [255, 61, 0]];
export function heat(t) {
  const seg = Math.max(0, Math.min(1, t)) * (STOPS.length - 1);
  const i = Math.min(Math.floor(seg), STOPS.length - 2);
  const c = STOPS[i].map((a, k) => Math.round(a + (STOPS[i + 1][k] - a) * (seg - i)));
  return `rgb(${c[0]}, ${c[1]}, ${c[2]})`;
}
export const HEAT_CSS = `linear-gradient(90deg, ${STOPS.map((s) => `rgb(${s})`).join(", ")})`;

const quad = (a, c, b, t) => {
  const u = 1 - t;
  return [u * u * a[0] + 2 * u * t * c[0] + t * t * b[0], u * u * a[1] + 2 * u * t * c[1] + t * t * b[1]];
};
const dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
const f = (n) => n.toFixed(2);

const SAMPLES = 48;
const BODY = 14;

/**
 * Tapered arrow from node a to node b. A->B and B->A bow to opposite sides, and
 * the bow grows until the curve clears any player standing in between.
 * Nodes are {x, y, reach}, where reach is the radius including rings.
 * `d` always has the same command count, so two versions can be interpolated.
 */
export function buildEdge(a, b, width, others) {
  const A = [a.x, a.y], B = [b.x, b.y];
  const len = dist(A, B) || 1;
  const nx = -(B[1] - A[1]) / len, ny = (B[0] - A[0]) / len;
  const base = Math.max(len * 0.12, 3.6);

  // Neighbours standing shoulder to shoulder leave almost no gap, so their link
  // has to swing out to the side to be seen at all.
  const gap = len - a.reach - b.reach;

  let best = null;
  for (const extra of [0, 4, 8, 12, 16]) {
    const off = base + extra;
    const C = [(A[0] + B[0]) / 2 + nx * off, (A[1] + B[1]) / 2 + ny * off];
    let overlap = gap < 8 ? Math.max(0, 11 - off) : 0;
    for (const o of others) {
      let near = Infinity;
      for (let i = 0; i <= 20; i++) near = Math.min(near, dist(quad(A, C, B, i / 20), [o.x, o.y]));
      overlap += Math.max(0, o.reach + width / 2 + 0.4 - near);
    }
    if (!best || overlap < best.overlap - 0.01) best = { C, overlap };
    if (overlap === 0) break;
  }
  const { C } = best;

  // Trim to the rim of both circles, then resample by arc length.
  let t0 = 0, t1 = 1;
  while (t0 < 0.45 && dist(quad(A, C, B, t0), A) < a.reach + 0.4) t0 += 0.01;
  while (t1 > 0.55 && dist(quad(A, C, B, t1), B) < b.reach + 0.5) t1 -= 0.01;
  const raw = Array.from({ length: SAMPLES + 1 }, (_, i) => quad(A, C, B, t0 + ((t1 - t0) * i) / SAMPLES));
  const acc = [0];
  for (let i = 1; i < raw.length; i++) acc.push(acc[i - 1] + dist(raw[i - 1], raw[i]));
  const length = acc[SAMPLES];
  const at = (s) => {
    const want = Math.max(0, Math.min(length, s));
    let i = 1;
    while (i < SAMPLES && acc[i] < want) i++;
    const k = (want - acc[i - 1]) / (acc[i] - acc[i - 1] || 1);
    return [raw[i - 1][0] + (raw[i][0] - raw[i - 1][0]) * k, raw[i - 1][1] + (raw[i][1] - raw[i - 1][1]) * k];
  };

  const head = Math.min(1.5 + width * 0.8, length * 0.45);
  const neck = length - head;
  const left = [], right = [];
  let n = [0, 0], p;
  for (let i = 0; i <= BODY; i++) {
    const s = (neck * i) / BODY;
    p = at(s);
    const q1 = at(s - 0.3), q2 = at(s + 0.3), m = dist(q1, q2) || 1;
    n = [-(q2[1] - q1[1]) / m, (q2[0] - q1[0]) / m];
    const h = (width * (0.35 + 0.65 * (i / BODY))) / 2;
    left.push([p[0] + n[0] * h, p[1] + n[1] * h]);
    right.unshift([p[0] - n[0] * h, p[1] - n[1] * h]);
  }
  const w = width / 2 + 0.75;
  const outline = [...left, [p[0] + n[0] * w, p[1] + n[1] * w], at(length), [p[0] - n[0] * w, p[1] - n[1] * w], ...right];
  const toPath = (pts) => "M" + pts.map((q) => `${f(q[0])} ${f(q[1])}`).join("L");
  return { d: toPath(outline) + "Z", trace: toPath(raw.filter((_, i) => i % 4 === 0)), length, at };
}
