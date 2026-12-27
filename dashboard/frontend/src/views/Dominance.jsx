import { useMemo, useState } from "react";
import { useApi } from "../lib/api.js";
import { projectRect } from "../lib/geometry.js";
import { C } from "../lib/roles.js";
import { Pitch, useEnterDelay } from "../components/Pitch.jsx";
import { ErrorNote, Key, Skeleton } from "../components/Bits.jsx";

const OWNER = { a: C.good, contested: C.even, b: C.bad };

function side(net, id, color, ink) {
  const nodes = net.nodes.map((n) => ({
    ...n, key: `${id}${n.idx}`, side: id, x: id === "b" ? 120 - n.x : n.x, y: id === "b" ? 80 - n.y : n.y, fill: color, ink, small: true, team: net.name,
  }));
  const top = [...net.edges].sort((p, q) => q.weight - p.weight).slice(0, 9);
  const max = top[0]?.weight ?? 1;
  const edges = top.map((e) => ({
    key: `${id}${net.name}${net.formation_label}:${e.src_idx}-${e.dst_idx}`, from: `${id}${e.src_idx}`, to: `${id}${e.dst_idx}`,
    strength: e.weight / max, color, width: 0.4 + (e.weight / max) * 0.9, opacity: 0.85,
  }));
  return { nodes, edges };
}

// Positions are schematic, so two players can land on the same spot. Slide them apart.
function separate(as, bs) {
  const B = bs.map((n) => ({ ...n }));
  const A = as.map((n) => ({ ...n }));
  for (let pass = 0; pass < 6; pass++) for (const a of A) for (const b of B) {
    const dx = b.x - a.x, dy = b.y - a.y, gap = 9 - Math.hypot(dx, dy);
    if (gap <= 0) continue;
    const dir = dx < 0 ? -1 : 1;
    a.x -= (dir * gap) / 2; b.x += (dir * gap) / 2;
  }
  return [...A, ...B];
}

export function Dominance({ sel }) {
  const { data: d, error, retry } = useApi(
    `/api/dominance?team_a=${sel.team.team_id}&form_a=${sel.formation}&team_b=${sel.opp.team_id}&form_b=${sel.oppFormation}`);
  const [node, setNode] = useState(null);
  const enterDelay = useEnterDelay(d ? `${d.team_a.name}${d.team_a.formation_label}${d.team_b.name}${d.team_b.formation_label}` : null);

  const { nodes, edges } = useMemo(() => {
    if (!d) return { nodes: [], edges: [] };
    const a = side(d.team_a, "a", C.you, "#04212a"), b = side(d.team_b, "b", C.opp, "#3a0712");
    return { nodes: separate(a.nodes, b.nodes), edges: a.edges.flatMap((e, i) => [e, b.edges[i]]).filter(Boolean) };
  }, [d]);
  const focus = useMemo(() => {
    if (node === null) return null;
    const hit = edges.filter((e) => e.from === node || e.to === node);
    return { edges: new Set(hit.map((e) => e.key)), nodes: new Set([node, ...hit.flatMap((e) => [e.from, e.to])]) };
  }, [node, edges]);

  if (error) return <ErrorNote error={error} retry={retry} />;
  const own = { a: 0, contested: 0, b: 0 };
  d?.zones.forEach((z) => own[z.owner]++);

  return (
    <div className="grid-pitch">
      <section>
        <Pitch label={d ? `Dominance map, ${d.team_a.name} against ${d.team_b.name}` : "Dominance map"} nodes={nodes} edges={edges}
          enterDelay={enterDelay} focus={focus} activeNode={node} onNode={setNode}
          under={(vertical) => d?.zones.map((z) => (
            <rect key={`${z.row}${z.col}`} className="zone" {...projectRect(z, vertical)} fill={OWNER[z.owner]} stroke={OWNER[z.owner]} />
          ))} />
      </section>
      <aside className="side">
        {!d ? <Skeleton /> : (
          <>
            <h3>Zone control</h3>
            <div className="control" role="img" aria-label={`${d.team_a.name} control ${own.a} zones, ${own.contested} contested, ${d.team_b.name} control ${own.b}`}>
              {["a", "contested", "b"].flatMap((o) => Array.from({ length: own[o] }, (_, i) => <i key={o + i} style={{ background: OWNER[o] }} />))}
            </div>
            <dl className="control-count">
              <div><dd>{own.a}</dd><dt>{d.team_a.name}</dt></div>
              <div><dd>{own.contested}</dd><dt>Contested</dt></div>
              <div><dd>{own.b}</dd><dt>{d.team_b.name}</dt></div>
            </dl>
            <p className="note">A team controls a zone when its passing presence there is more than 20% above the other side's.</p>
            <h3>Legend</h3>
            <ul className="keys bars">
              <Key color={C.good}>Your control</Key><Key color={C.even}>Contested</Key><Key color={C.bad}>Their control</Key>
            </ul>
            <ul className="keys">
              <Key color={C.you}>{d.team_a.name}, attacking <span className="wide-only">right</span><span className="narrow-only">up</span></Key>
              <Key color={C.opp}>{d.team_b.name}, attacking <span className="wide-only">left</span><span className="narrow-only">down</span></Key>
            </ul>
            <p className="muted small">Shows the 9 strongest links for each team.</p>
          </>
        )}
      </aside>
    </div>
  );
}
