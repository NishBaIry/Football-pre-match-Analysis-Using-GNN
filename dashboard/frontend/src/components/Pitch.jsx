import { memo, useId, useMemo, useState } from "react";
import { AnimatePresence } from "motion/react";
import { buildEdge, project, viewBox } from "../lib/geometry.js";
import { C, pct, roleDescription } from "../lib/roles.js";
import { useReduced, useVertical } from "../lib/media.js";
import turfUrl from "../assets/turf.webp";
import { Edge } from "./Edge.jsx";
import { FlowCanvas } from "./FlowCanvas.jsx";

function Goal({ id }) {
  return (
    <g>
      <path d="M0 35.4H-3V44.6H0Z" fill="#03100a" fillOpacity=".35" transform="translate(-.3 .5)" />
      <path d="M0 36H-2.700V44H0Z" fill={`url(#${id}net)`} />
      <path d="M0 36H-2.700V44H0" fill="none" stroke="#fff" strokeOpacity=".7" strokeWidth=".2" />
      <path d="M0 35.800V44.200" stroke="#fff" strokeWidth=".7" strokeLinecap="round" />
    </g>
  );
}

/** Grass, markings and furniture. Its own layer, so animating links never repaints it. */
const Turf = memo(function Turf({ vertical, vb }) {
  const id = useId();
  return (
    <svg viewBox={vb} className="turf" aria-hidden="true">
      <defs>
        <pattern id={`${id}net`} width=".7" height=".7" patternUnits="userSpaceOnUse">
          <path d="M0 0 .7 .7M.7 0 0 .7" stroke="#fff" strokeOpacity=".55" strokeWidth=".07" />
        </pattern>
      </defs>
      <g transform={vertical ? "matrix(0 -1 1 0 0 120)" : undefined}>
        <image href={turfUrl} x="-4" y="-4" width="128" height="88" preserveAspectRatio="none" />
        <g fill="none" stroke="#f4fff8" strokeOpacity=".74" strokeWidth=".34">
          <path d="M0 0H120V80H0ZM60 0V80M0 18H18V62H0M120 18H102V62H120M0 30H6V50H0M120 30H114V50H120" />
          <circle cx="60" cy="40" r="9.150" />
          <path d="M18 32.700A9.150 9.150 0 0 1 18 47.300M102 32.700A9.150 9.150 0 0 0 102 47.300" />
          <path d="M1.200 0A1.200 1.200 0 0 1 0 1.200M118.800 0A1.200 1.200 0 0 0 120 1.200M1.200 80A1.200 1.200 0 0 0 0 78.800M118.800 80A1.200 1.200 0 0 1 120 78.800" />
        </g>
        <g fill="#f4fff8" fillOpacity=".8"><circle cx="60" cy="40" r=".6" /><circle cx="12" cy="40" r=".5" /><circle cx="108" cy="40" r=".5" /></g>
        <Goal id={id} />
        <g transform="translate(120 0) scale(-1 1)"><Goal id={id} /></g>
        {[[0, 0], [120, 0], [0, 80], [120, 80]].map(([x, y]) => (
          <g key={`${x}-${y}`} transform={`translate(${x} ${y})`}>
            <path d="M0 0 1.500 1.100" stroke="#03100a" strokeOpacity=".4" strokeWidth=".3" />
            <path d="M0 0 1.700-.7 .5-1.700Z" fill="#fbbf24" />
            <circle r=".32" fill="#fff" />
          </g>
        ))}
      </g>
    </svg>
  );
});

function PlayerCard({ n, box }) {
  const left = ((n.px - box[0]) / box[2]) * 100;
  const below = (n.py - box[1]) / box[3] < 0.48;
  const top = ((n.py + (below ? 1 : -1) * (n.reach + 1) - box[1]) / box[3]) * 100;
  const rows = n.facts || [
    ["Involvement", pct(n.importance)],
    n.open_play_goals > 0 && ["Open-play goals", n.open_play_goals],
    n.xg > 0 && ["Expected goals (xG)", n.xg],
  ].filter(Boolean);
  const pills = n.roles?.map((r) => [r.pill, "", r.color])
    ?? [n.is_critical && ["Key position", "press"], n.is_threat && ["Goal threat: man-mark", "mark"]].filter(Boolean);
  return (
    <div className={`card ${below ? "is-below" : "is-above"}`} style={{ left: `clamp(124px, ${left}%, calc(100% - 124px))`, top: `${top}%` }}>
      <div className="card-in">
        <div className="card-head">
          <span className="card-abbr">{n.abbr}</span>
          <div><b>{n.player || n.name}</b><span>{n.team ? `${n.name}, ${n.team}` : n.name}</span></div>
        </div>
        <p>{roleDescription(n.pos_id)}</p>
        {pills.length > 0 && (
          <div className="pills">
            {pills.map(([text, kind, color]) => (
              <span key={text} className={`pill ${kind}`} style={color && { background: `color-mix(in srgb, ${color} 26%, transparent)` }}>{text}</span>
            ))}
          </div>
        )}
        <dl>{rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
      </div>
    </div>
  );
}

const radius = (n, small) => (2.4 + (n.importance || 0.4) * 1.9) * (small ? 0.92 : 1);

/**
 * nodes: [{key, x, y, fill, marks, names, small, rings, roles, facts, ...player}]
 * edges: [{key, from, to, width, color, opacity, strength}] strongest first
 * focus: null | {nodes:Set, edges:Set} — anything outside the set dims
 */
export function Pitch({ label, nodes = [], edges = [], enterDelay = 0, flow = false, focus, activeNode, onNode, cards = true, under, children }) {
  const vertical = useVertical();
  const reduce = useReduced();
  const box = useMemo(() => viewBox(vertical), [vertical]);
  const vb = box.join(" ");

  const placed = useMemo(() => nodes.map((n) => {
    const [px, py] = project(n.x, n.y, vertical);
    const r = radius(n, n.small);
    const reach = r + (n.marks ? (n.is_threat ? 2.2 : n.is_critical ? 1.3 : 0) : 0) + (n.rings?.length ?? 0) * 0.9;
    return { ...n, px, py, r, reach };
  }), [nodes, vertical]);

  const built = useMemo(() => {
    const at = new Map(placed.map((n) => [n.key, { x: n.px, y: n.py, reach: n.reach, side: n.side }]));
    return edges.map((e, i) => {
      const a = at.get(e.from), b = at.get(e.to);
      const others = [...at.values()].filter((o) => o !== a && o !== b && o.side === a.side);
      return { ...e, geo: buildEdge(a, b, e.width, others), delay: enterDelay + Math.min(i * 30, 480) };
    });
  }, [edges, placed, enterDelay]);

  const card = cards && placed.find((n) => n.key === activeNode);

  return (
    <div className="stage" style={{ aspectRatio: `${box[2]} / ${box[3]}` }}>
      <Turf vertical={vertical} vb={vb} />
      <svg viewBox={vb} className="links-layer" role="img" aria-label={label}>
        {under?.(vertical)}
        {/* Painted weakest first so the strongest links sit on top. */}
        <AnimatePresence>
          {[...built].reverse().map((e) => (
            <Edge key={e.key} geo={e.geo} color={e.color} opacity={e.opacity} delay={e.delay}
              dim={!!focus && !focus.edges.has(e.key)} reduce={reduce} />
          ))}
        </AnimatePresence>
      </svg>
      {flow && <FlowCanvas edges={built} box={box} on={!reduce} focus={focus?.edges} />}
      <svg viewBox={vb} className="players">
        {placed.map((n) => (
          <g key={n.key} className={focus && !focus.nodes.has(n.key) ? "node is-dim" : "node"}
            style={{ transform: `translate(${n.px}px, ${n.py}px)` }}
            tabIndex={onNode ? 0 : undefined} role="img"
            aria-label={`${n.player || n.name}, ${n.name}${n.marks && n.is_critical ? ", key position" : ""}${n.marks && n.is_threat ? ", goal threat" : ""}${n.roles ? `, ${n.roles.map((r) => r.pill).join(", ")}` : ""}`}
            onPointerEnter={onNode && (() => onNode(n.key))}
            onPointerLeave={onNode && ((ev) => ev.pointerType === "mouse" && onNode(null))}
            onFocus={onNode && (() => onNode(n.key))}
            onBlur={onNode && (() => onNode(null))}
          >
            <ellipse cy={n.r * 0.35} rx={n.r * 1.06} ry={n.r * 0.9} fill="#03100a" fillOpacity=".4" />
            {n.marks && n.is_critical && <circle r={n.r + 1.1} fill="none" stroke={C.crit} strokeWidth=".5" />}
            {n.marks && n.is_threat && <circle r={n.r + 2} fill="none" stroke={C.threat} strokeWidth=".6" strokeDasharray="1.4 1.2" />}
            {n.rings?.map((color, i) => <circle key={color} r={n.r + 0.6 + i * 0.9} fill="none" stroke={color} strokeWidth=".7" />)}
            <circle className="dot" r={n.r} fill={n.fill} stroke="#fff" strokeWidth=".35" />
            <text className="abbr" y=".78" fontSize={n.small ? 2 : 2.25} fill={n.ink || "#fff"}>{n.abbr}</text>
            {n.names && <text className="name" y={n.reach + (vertical ? 3 : 2.5)} fontSize={vertical ? 3.3 : 2.7}>{n.player || n.name}</text>}
          </g>
        ))}
      </svg>
      {card && <PlayerCard key={card.key} n={card} box={box} />}
      {children}
    </div>
  );
}

/** Edge entrance delay: a beat on first view, longer when players glide first. */
export function useEnterDelay(shapeKey) {
  const [prev, setPrev] = useState(shapeKey);
  const [delay, setDelay] = useState(120);
  if (shapeKey !== prev) {
    setPrev(shapeKey);
    setDelay(prev ? 320 : 120);
  }
  return delay;
}

export const markFill = (n, base) => (n.is_critical ? C.crit : n.is_threat ? C.threat : base);
