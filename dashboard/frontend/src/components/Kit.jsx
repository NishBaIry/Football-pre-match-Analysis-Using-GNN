import { useId } from "react";

// Plain shirts in each club's home colours. No crests, sponsors or maker marks.
const KITS = {
  215: ["stripes", "#e2293b", "#f7f7f7"], 212: ["stripes", "#cf2338", "#f7f7f7"],
  217: ["stripes", "#a3123f", "#1c3f94"], 209: ["plain", "#8fc6ea", "#f7f7f7"],
  322: ["stripes", "#1d3f8f", "#9c1b3d"], 214: ["stripes", "#2a6fc9", "#f7f7f7"],
  216: ["plain", "#1f57b8", "#16408a"], 1049: ["hoops", "#d3202f", "#f7f7f7"],
  208: ["plain", "#f9dd2d", "#2255b0"], 221: ["halves", "#1b4596", "#a0183f"],
  223: ["stripes", "#5fb0e6", "#f7f7f7"], 219: ["stripes", "#2b62bd", "#f7f7f7"],
  360: ["sash", "#f7f7f7", "#dc2430"], 218: ["stripes", "#149a55", "#f7f7f7"],
  220: ["plain", "#f7f7f7", "#c9ccd6"], 210: ["stripes", "#1f5fbf", "#f7f7f7"],
  213: ["plain", "#f7f7f7", "#d4202f"], 1041: ["stripes", "#d8232f", "#f7f7f7"],
  207: ["plain", "#f7f7f7", "#23262d"], 222: ["plain", "#fbe14a", "#e0bd20"],
};
const SHIRT = "M13 4 4 9 1 18l6 2.5 2-3V37h22V17.5l2 3 6-2.5-3-9-9-5c-1.6 2.2-4 3.2-7 3.2S14.600 6.200 13 4Z";

export function Kit({ teamId, size = 40 }) {
  const id = useId();
  const [type, a, b] = KITS[teamId] || ["plain", "#3b82f6", "#f7f7f7"];
  return (
    <svg className="kit" width={size} height={size} viewBox="0 0 40 40" aria-hidden="true">
      <clipPath id={id}><path d={SHIRT} /></clipPath>
      <g clipPath={`url(#${id})`}>
        <rect width="40" height="40" fill={a} />
        {type === "stripes" && [10.7, 17.900, 25.1].map((x) => <rect key={x} x={x} width="3.800" height="40" fill={b} />)}
        {type === "hoops" && [9, 18, 27].map((y) => <rect key={y} y={y} width="40" height="4.500" fill={b} />)}
        {type === "halves" && <rect x="20" width="20" height="40" fill={b} />}
        {type === "sash" && <path d="M8 10 14 6 32 32v7Z" fill={b} />}
        {type === "plain" && <path d="M0 16.500 8 20v2L0 19ZM40 16.500 32 20v2l8-3Z" fill={b} />}
        <path d="M12 2c1.600 4 4.600 5.800 8 5.800S26.400 6 28 2l1.500 2c-2 4-5.300 6-9.500 6s-7.500-2-9.500-6Z" fill={type === "stripes" || type === "halves" ? a : b} />
        <path d="M9 17v20h5c-2.500-6-3.500-13-5-20ZM31 17v20h-4c2-6 3-13 4-20Z" fill="#000" fillOpacity=".13" />
      </g>
      <path d={SHIRT} fill="none" stroke="#fff" strokeOpacity=".22" />
    </svg>
  );
}
