import { useMemo, useState } from "react";
import { useApi } from "../lib/api.js";
import { HEAT_CSS, heat } from "../lib/geometry.js";
import { C, games } from "../lib/roles.js";
import { useReduced } from "../lib/media.js";
import { Pitch, markFill, useEnterDelay } from "../components/Pitch.jsx";
import { ErrorNote, Key, Skeleton, Stats } from "../components/Bits.jsx";

const VENUES = [["both", "Both"], ["home", "Home"], ["away", "Away"], ["compare", "Compare"]];
const TAG_COLOR = { home_only: C.you, away_only: C.away, shared: C.shared };
const TOP = 16;
const strongest = (list, k) => [...list].sort((a, b) => b.weight - a.weight).slice(0, k);

function networkEdges(d, venue) {
  if (venue === "compare") {
    const max = Math.max(...d.home_away.map((e) => e.weight), 0.001);
    // Every venue-specific link, plus a few shared ones for context.
    return [...strongest(d.home_away.filter((e) => e.tag !== "shared"), Infinity),
      ...strongest(d.home_away.filter((e) => e.tag === "shared"), 8)]
      .map((e) => {
        const t = e.weight / max, shared = e.tag === "shared";
        return { ...e, strength: shared ? 0 : t, color: TAG_COLOR[e.tag], width: shared ? 0.5 : 0.6 + t * 1.1, opacity: shared ? 0.8 : 0.95 };
      });
  }
  const pool = venue === "both" ? d.edges
    : d.home_away.map((e) => ({ ...e, weight: e[`${venue}_weight`] })).filter((e) => e.weight > 0);
  const top = strongest(pool, TOP);
  const max = top[0]?.weight ?? 1, min = top.at(-1)?.weight ?? 0;
  return top.map((e) => {
    const t = max > min ? (e.weight - min) / (max - min) : 1;
    return { ...e, strength: t, color: heat(t), width: 0.55 + t * 1.25, opacity: 0.8 + t * 0.2 };
  });
}

export function Network({ sel, update, flow, setFlow }) {
  const { data: d, error, retry } = useApi(`/api/network/${sel.team.team_id}/${sel.formation}`);
  const [node, setNode] = useState(null);
  const [link, setLink] = useState(null);
  const reduce = useReduced();
  const { venue } = sel;
  const shape = d ? `${d.team_id}-${d.formation}` : null;
  const enterDelay = useEnterDelay(shape);

  const nodes = useMemo(() => (d?.nodes || []).map((n) => ({
    ...n, key: n.idx, marks: true, names: true, fill: markFill(n, venue === "compare" ? "#64748b" : C.node),
  })), [d, venue]);
  const edges = useMemo(() => (d ? networkEdges(d, venue).map((e) => ({
    ...e, key: `${shape}:${e.src_idx}-${e.dst_idx}`, from: e.src_idx, to: e.dst_idx,
  })) : []), [d, venue, shape]);

  const focus = useMemo(() => {
    const hit = link ? edges.filter((e) => e.key === link) : node !== null ? edges.filter((e) => e.from === node || e.to === node) : null;
    if (!hit || (link && !hit.length)) return null;
    return { edges: new Set(hit.map((e) => e.key)), nodes: new Set([node, ...hit.flatMap((e) => [e.from, e.to])]) };
  }, [node, link, edges]);

  if (error) return <ErrorNote error={error} retry={retry} />;

  const name = (i) => d.nodes[i].player || d.nodes[i].name;
  const noGames = d && ((venue === "home" && !d.n_home && "home") || (venue === "away" && !d.n_away && "away"));
  const count = (tag) => d.home_away.filter((e) => e.tag === tag).length;
  const note = d && {
    both: `Combined network across all ${games(d.n_matches)}.`,
    home: `Home network only (${games(d.n_home)}). Player markers stay season-wide.`,
    away: `Away network only (${games(d.n_away)}). Player markers stay season-wide.`,
    compare: `Home (${games(d.n_home)}) and away (${games(d.n_away)}) links overlaid.`,
  }[venue];

  return (
    <div className="grid-pitch">
      <section>
        <Pitch label={d ? `${d.team_name} ${d.formation_label} passing network` : "Passing network"} nodes={nodes} edges={edges}
          enterDelay={enterDelay} flow={flow} focus={focus} activeNode={node} onNode={setNode}>
          {noGames && (
            <div className="empty">
              <b>No {noGames} matches</b>
              <p>{d.team_name} only used the {d.formation_label} {noGames === "home" ? "away from home" : "at home"} this season.</p>
              <button type="button" className="btn" onClick={() => update({ venue: "both" })}>Show all matches</button>
            </div>
          )}
        </Pitch>
      </section>

      <aside className="side">
        <fieldset className="segment">
          <legend>Matches</legend>
          {VENUES.map(([id, label]) => (
            <label key={id}><input type="radio" name="venue" checked={venue === id} onChange={() => update({ venue: id })} /><span>{label}</span></label>
          ))}
        </fieldset>
        {!d ? <Skeleton /> : (
          <>
            <p className="muted note">{note}</p>
            <label className="switch">
              <span>Pass flow<small>{reduce ? "Off because your system reduces motion" : "Pulses run from passer to receiver"}</small></span>
              <input type="checkbox" role="switch" checked={flow && !reduce} disabled={reduce} onChange={(e) => setFlow(e.target.checked)} />
            </label>

            {venue === "compare" ? (
              <>
                <h3>Links by venue</h3>
                <Stats rows={[["Home only", count("home_only")], ["Away only", count("away_only")], ["Shared", count("shared")]]} />
              </>
            ) : edges.length > 0 && (
              <>
                <h3>Strongest links</h3>
                <ol className="links" onPointerLeave={() => setLink(null)}>
                  {edges.slice(0, 5).map((e) => (
                    <li key={e.key} onPointerEnter={() => setLink(e.key)}>
                      <i style={{ background: e.color }} />
                      <span>{name(e.from)} <span className="muted">to</span> {name(e.to)}</span>
                      <b>{(e.weight * 90).toFixed(1)}</b>
                    </li>
                  ))}
                </ol>
                <p className="muted small">Passes per 90 minutes</p>
              </>
            )}

            <h3>Legend</h3>
            {venue === "compare" ? (
              <ul className="keys bars">
                <Key color={C.you}>Home only</Key><Key color={C.away}>Away only</Key><Key color={C.shared}>Both (strongest 8)</Key>
              </ul>
            ) : (
              <div className="heat"><i style={{ background: HEAT_CSS }} /><span>Fewer passes</span><span>More</span></div>
            )}
            <ul className="keys">
              <Key color={C.crit} ring="ring">Key position in the build-up</Key>
              <Key color={C.threat} ring="dash">Goal threat: man-mark</Key>
              <Key color={venue === "compare" ? "#64748b" : C.node}>Bigger circle, more involved</Key>
            </ul>
            {venue !== "compare" && <p className="muted small">Shows the {Math.min(TOP, edges.length)} strongest links. Arrows point to the receiver.</p>}
          </>
        )}
      </aside>
    </div>
  );
}
