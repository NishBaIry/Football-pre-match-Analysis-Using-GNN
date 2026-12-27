import { useMemo, useState } from "react";
import { useApi } from "../lib/api.js";
import { C, games, pct } from "../lib/roles.js";
import { Pitch } from "../components/Pitch.jsx";
import { ErrorNote, Skeleton } from "../components/Bits.jsx";

const count = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
const takesSetPieces = (p) => p.set_pieces >= 5 && p.set_pieces >= p.chances / 4;

const ROLES = [
  {
    id: "scorers", title: "Main scorers", pill: "Scorer", color: C.threat,
    how: "goals, without penalties",
    main: (p) => p.goals, more: (p) => `${count(p.shots, "shot")}, ${p.xg.toFixed(1)} xG`,
    facts: (p) => [["Goals", p.goals], ["Shots", p.shots], ["Expected goals (xG)", p.xg.toFixed(1)]],
  },
  {
    id: "creators", title: "Main creators", pill: "Creator", color: C.you,
    how: "passes that led to a shot",
    main: (p) => p.chances, more: (p) => `${count(p.assists, "assist")}, ${p.into_box} into the box`,
    facts: (p) => [["Passes that led to a shot", p.chances], ["Of those, from set pieces", p.set_pieces], ["Assists", p.assists], ["Passes into the box", p.into_box]],
  },
  {
    id: "builders", title: "Build-up players", pill: "Build-up", color: C.build,
    how: "passes at least a quarter closer to goal",
    main: (p) => p.forward, more: (p) => `${pct(p.completion)} of all passes completed`,
    facts: (p) => [["Passes forward", p.forward], ["Passes completed", pct(p.completion)]],
  },
];

const ATTACK = [
  ["shots", "Shots", (v) => v.toFixed(1)],
  ["into_box", "Passes into the box", (v) => v.toFixed(1)],
  ["possession", "Share of the passes", pct],
  ["pass_length", "Average pass length", (v) => `${v.toFixed(1)} yd`],
];

/** One entry per listed player, with every role they have. */
function listed(d) {
  const all = new Map();
  for (const role of ROLES) {
    for (const p of d[role.id]) {
      const seen = all.get(p.player) || { player: p.player, short: p.short, idx: p.idx, roles: [], facts: [] };
      seen.roles.push(role);
      seen.facts.push(...role.facts(p));
      all.set(p.player, seen);
    }
  }
  return [...all.values()];
}

export function Scout({ sel }) {
  const { data: d, error, retry } = useApi(`/api/scout/${sel.team.team_id}/${sel.formation}`);
  const [node, setNode] = useState(null);
  const [player, setPlayer] = useState(null);

  const nodes = useMemo(() => {
    if (!d) return [];
    const people = listed(d);
    return d.nodes.map((n) => {
      // Two listed players can share a position: show the one pointed at, then the usual starter.
      const here = people.filter((p) => p.idx === n.idx);
      const who = here.find((p) => p.player === player) || here.find((p) => p.short === n.player) || here[0];
      const plain = { ...n, key: n.idx, is_critical: false, is_threat: false, names: !!who, fill: "#64748b", facts: [] };
      if (!who) return plain;
      return { ...plain, player: who.short, listed: who.player, fill: who.roles[0].color, ink: C.ink, facts: who.facts, roles: who.roles, rings: who.roles.slice(1).map((r) => r.color) };
    });
  }, [d, player]);
  const focus = useMemo(() => {
    const on = nodes.filter((n) => (player ? n.listed === player : node !== null ? n.key === node : n.listed));
    return { nodes: new Set(on.map((n) => n.key)), edges: new Set() };
  }, [nodes, node, player]);

  if (error) return <ErrorNote error={error} retry={retry} />;
  if (!d) return <Skeleton lines={10} />;
  const pointed = player ?? nodes.find((n) => n.key === node)?.listed;

  return (
    <div className="grid-scout">
      <section className="scout-pitch">
        <Pitch label={`Players to watch in the ${d.team_name} ${d.formation_label}`} nodes={nodes} focus={focus} activeNode={node} onNode={setNode} />
      </section>

      <div className="scout-players">
        {ROLES.map((role) => (
          <section key={role.id}>
            <h3><i style={{ background: role.color }} />{role.title}<span className="muted small">{role.how}</span></h3>
            <ul className="picks">
              {d[role.id].map((p) => (
                <li key={p.player} className={pointed === p.player ? "is-on" : ""} onPointerEnter={() => setPlayer(p.player)} onPointerLeave={() => setPlayer(null)}>
                  <span className="tag" style={{ background: role.color }}>{d.nodes[p.idx]?.abbr ?? "Sub"}</span>
                  <span className="who"><b title={p.player}>{p.player}</b><span className="muted">{role.id === "creators" && takesSetPieces(p) ? "Takes set pieces" : d.nodes[p.idx]?.name ?? "Substitute"}</span></span>
                  <span className="num"><b>{role.main(p)}</b><span>{role.more(p)}</span></span>
                </li>
              ))}
            </ul>
          </section>
        ))}
      </div>

      <section className="averages">
        <h3>How they attack<span className="muted small">per match, over {games(d.n_matches)} in this formation</span></h3>
        <dl>
          {ATTACK.map(([id, label, show]) => (
            <div key={id}><dt>{label}<span>La Liga {show(d.attack[id].league)}</span></dt><dd>{show(d.attack[id].value)}</dd></div>
          ))}
        </dl>
      </section>
    </div>
  );
}
