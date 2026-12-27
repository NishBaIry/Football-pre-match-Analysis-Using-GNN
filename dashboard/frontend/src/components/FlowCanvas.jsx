import { useEffect, useRef } from "react";

const SPEED = 30;      // pitch units per second, the same for every link
const TAIL = 6;
const DOTS = 7;

/**
 * Light pulses that run from passer to receiver. Stronger links fire more often.
 * Drawn on one canvas so the SVG beneath never repaints while they move.
 */
export function FlowCanvas({ edges, box, on, focus }) {
  const ref = useRef(null);
  const live = useRef({});
  live.current = { edges, focus };

  useEffect(() => {
    const canvas = ref.current;
    if (!on) return;
    const ctx = canvas.getContext("2d");
    const born = new Map();
    let raf, scale = 1;

    const fit = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(canvas.clientWidth * dpr);
      canvas.height = Math.round(canvas.clientHeight * dpr);
      scale = canvas.width / box[2];
    };
    const ro = new ResizeObserver(fit);
    ro.observe(canvas);
    fit();

    const frame = (now) => {
      const { edges, focus } = live.current;
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.setTransform(scale, 0, 0, scale, -box[0] * scale, -box[1] * scale);

      const seen = new Set();
      edges.forEach((e, i) => {
        seen.add(e.key);
        // Wait for the link to finish drawing, then offset so pulses don't sync up.
        if (!born.has(e.key)) born.set(e.key, now + e.delay + 500 + (i * 137) % 700);
        if (focus && !focus.has(e.key)) return;
        const age = (now - born.get(e.key)) / 1000;
        if (age < 0) return;
        const every = 3 - 2 * e.strength;
        const total = e.geo.length + TAIL;
        for (let head = (age % every) * SPEED, n = Math.floor(age / every); n >= 0 && head < total; n--, head += every * SPEED) {
          for (let k = 0; k < DOTS; k++) {
            const s = head - (TAIL * k) / DOTS;
            if (s < 0 || s > e.geo.length) continue;
            const [x, y] = e.geo.at(s);
            const fade = 1 - k / DOTS;
            ctx.globalAlpha = fade * fade * 0.95;
            ctx.fillStyle = "#fff";
            ctx.beginPath();
            ctx.arc(x, y, (0.32 + e.width * 0.26) * (0.45 + 0.55 * fade), 0, 6.2832);
            ctx.fill();
          }
        }
      });
      for (const key of born.keys()) if (!seen.has(key)) born.delete(key);
      raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);

    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    };
  }, [on, box]);

  return <canvas ref={ref} className="flow" aria-hidden="true" />;
}
