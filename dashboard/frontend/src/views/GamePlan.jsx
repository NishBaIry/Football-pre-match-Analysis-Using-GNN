import { useMemo, useState } from "react";
import { useApi } from "../lib/api.js";
import { projectRect } from "../lib/geometry.js";
import { C, games } from "../lib/roles.js";
import { Pitch, useEnterDelay } from "../components/Pitch.jsx";
import { ErrorNote, Key, Skeleton } from "../components/Bits.jsx";

const MORE = "#f43f5e", LESS = "#2563eb", QUIET = "#cbd5e1";
const PLACE = ["left", "centre", "right"];
const WORD = { more: "More than usual", less: "Less than usual", usual: "About usual" };

function Choice({ legend, name, value, options, onPick }) {
  return (
    <fieldset className="choice">
      <legend>{legend}</legend>
      <div className="segment two">
        {options.map(([id, label]) => (
          <label key={id}><input type="radio" name={name} checked={value === id} onChange={() => onPick(id)} /><span>{label}</span></label>
        ))}
      </div>
    </fieldset>
  );
}

/** The further from usual, the stronger the colour. */
function zoneLook(z) {
  if (z.word === "usual") return { color: QUIET, opacity: 0.16 };
  return { color: z.word === "more" ? MORE : LESS, opacity: Math.min(0.26 + Math.abs(Math.log2(z.times)) * 0.27, 0.8) };
}

function Zones({ zones, vertical }) {
  return zones.map((z, i) => {
    const r = projectRect(z, vertical), { color, opacity } = zoneLook(z);
    // Numbers sit where players and links rarely go: by the goal line, or clear of midfield.
    const end = !vertical && z.x1 === 120;
    const x = end ? r.x + r.width - 1.6 : r.x + (vertical ? 1.6 : 7), anchor = end ? "end" : "start";
    const y = r.y + (vertical && z.x1 !== 120 ? 18 : 5);
    return (
      <g key={i} className="danger-zone">
        <title>{`${WORD[z.word]} from the ${PLACE[i % 3]}: ${z.expected} expected, ${z.usual} usual`}</title>
        <rect className="zone" {...r} fill={color} stroke={color} style={{ fillOpacity: opacity }} />
        <text x={x} y={y} textAnchor={anchor} className="zone-n">{z.expected.toFixed(1)}</text>
        <text x={x} y={y + 3} textAnchor={anchor} className="zone-x">{z.times.toFixed(1)}× usual</text>
      </g>
    );
  });
}

export function GamePlan({ sel, update, flow }) {
  const same = sel.team.team_id === sel.opp.team_id;
  if (same) {
    return (
      <div className="notice">
        <b>Pick two different teams</b>
        <p>{sel.team.name} can't play themselves. Choose another opponent above.</p>
      </div>
    );
  }
  return <Plan sel={sel} update={update} flow={flow} />;
}

function Plan({ sel, update, flow }) {
  const { data: d, error, retry } = useApi(
    `/api/gameplan?team=${sel.team.team_id}&form=${sel.formation}&opp=${sel.opp.team_id}&opp_form=${sel.oppFormation}&venue=${sel.at}`);
  const [node, setNode] = useState(null);
  const a = d?.[sel.side];
  const shape = a ? `${a.team_id}-${a.formation_label}` : null;
  const enterDelay = useEnterDelay(shape);

  const { nodes, edges, lit } = useMemo(() => {
    if (!a) return { nodes: [], edges: [], lit: null };
    const passers = new Set(a.players.map((p) => p.idx));
    const linked = new Set(a.links.flatMap((l) => [l.src_idx, l.dst_idx]));
    const most = a.links[0]?.shots ?? 1;
    return {
      nodes: a.nodes.map((n) => ({
        // The season's key-position and goal-threat marks belong to the Scout Report.
        ...n, is_critical: false, is_threat: false, key: n.idx, names: passers.has(n.idx) || linked.has(n.idx),
        fill: passers.has(n.idx) ? C.threat : linked.has(n.idx) ? "#0891b2" : "#64748b",
      })),
      edges: a.links.map((l) => ({
        key: `${shape}:${l.src_idx}-${l.dst_idx}`, from: l.src_idx, to: l.dst_idx, color: C.you, opacity: 1,
        strength: l.shots / most, width: 0.7 + (l.shots / most) * 0.9,
      })),
      lit: { nodes: new Set([...passers, ...linked]), edges: new Set(a.links.map((l) => `${shape}:${l.src_idx}-${l.dst_idx}`)) },
    };
  }, [a, shape]);
  const focus = node === null || !lit ? lit : { ...lit, nodes: new Set([...lit.nodes, node]) };

  if (error) return <ErrorNote error={error} retry={retry} />;
  const player = (i) => a.nodes[i].player || a.nodes[i].name;
  const top = d && Math.max(d.you.box_entries, d.opponent.box_entries, d.you.usual) * 1.05;

  return (
    <div className="grid-pitch">
      <section>
        <Pitch label={a ? `Where ${a.name}'s passes into the box are expected to come from` : "Game plan"} nodes={nodes} edges={edges}
          enterDelay={enterDelay} flow={flow} focus={focus} activeNode={node} onNode={setNode}
          under={(vertical) => a && <Zones zones={a.zones} vertical={vertical} />} />
      </section>

      <aside className="side plan">
        <Choice legend={`${sel.team.name} play`} name="at" value={sel.at} onPick={(at) => update({ at })} options={[["home", "At home"], ["away", "Away"]]} />
        <Choice legend="Show" name="side" value={sel.side} onPick={(side) => update({ side })} options={[["opponent", "Their attack"], ["you", "Your attack"]]} />
        {!d ? <Skeleton /> : (
          <>
            <h3>Expected passes into the box</h3>
            <dl className="versus">
              {[["you", C.you], ["opponent", C.opp]].map(([id, color]) => (
                <div key={id}>
                  <dt>{d[id].name}</dt><dd>{d[id].box_entries.toFixed(1)}</dd>
                  <i><i style={{ transform: `scaleX(${d[id].box_entries / top})`, background: color }} /><u style={{ left: `${(d[id].usual / top) * 100}%` }} /></i>
                </div>
              ))}
            </dl>
            <p className="muted small">The white mark is an average La Liga side: {d.you.usual}.</p>

            <h3>Most likely to play those passes</h3>
            <ul className="picks">
              {a.players.map((p) => (
                <li key={p.idx} onPointerEnter={() => setNode(p.idx)} onPointerLeave={() => setNode(null)}>
                  <span className="tag mark">{a.nodes[p.idx].abbr}</span>
                  <span className="who"><b>{player(p.idx)}</b><span className="muted">{a.nodes[p.idx].name}</span></span>
                  <span className="num"><b>{p.expected.toFixed(1)}</b><span>usual {p.usual.toFixed(1)}</span></span>
                </li>
              ))}
            </ul>

            <h3>Links that made the most open-play shots</h3>
            <ol className="links">
              {a.links.map((l) => (
                <li key={`${l.src_idx}-${l.dst_idx}`}>
                  <i style={{ background: C.you }} />
                  <span>{player(l.src_idx)} <span className="muted">to</span> {player(l.dst_idx)}</span>
                  <b>{l.shots}</b>
                </li>
              ))}
            </ol>
            <p className="muted small">Counted over {games(a.n_matches)} in this formation. Not a prediction.</p>

            <h3>Zones against an average side</h3>
            <ul className="keys bars">
              <Key color={MORE}>More danger than usual</Key>
              <Key color={QUIET}>About usual (within 15%)</Key>
              <Key color={LESS}>Less danger than usual</Key>
            </ul>
            <p className="muted small">{a.name} attack <span className="wide-only">left to right</span><span className="narrow-only">upward</span>. Each number is the passes into the box expected from that zone.</p>

            <details className="trust">
              <summary>How reliable is this?</summary>
              <p>The model was tested on 380 matches it had never seen.</p>
              <ul>
                <li><b>Passes into the box:</b> off by 3.2 on average, and right about which team has more in 76% of matches.</li>
                <li><b>Zones:</b> 66% of the "more than usual" zones really were.</li>
                <li><b>Players:</b> the least certain part. About 4 in 10 were among the real top two when the formation was known.</li>
              </ul>
            </details>
          </>
        )}
      </aside>
    </div>
  );
}
