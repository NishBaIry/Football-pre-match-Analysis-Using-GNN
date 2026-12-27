import { useMemo } from "react";
import { useApi } from "../lib/api.js";
import { C, formationLabel, games } from "../lib/roles.js";
import { Pitch } from "../components/Pitch.jsx";
import { Kit } from "../components/Kit.jsx";
import { FormationTiles } from "../components/Selection.jsx";
import { ErrorNote } from "../components/Bits.jsx";

export function TeamSelect({ sel, teams, update, goTo }) {
  const { data, error, retry } = useApi(`/api/network/${sel.team.team_id}/${sel.formation}`);
  const nodes = useMemo(() => (data?.nodes || []).map((n) => ({ ...n, key: n.idx, fill: C.node, names: true })), [data]);
  const current = sel.team.formations.find((f) => f.code === sel.formation);

  return (
    <div className="grid-teams">
      <section aria-label="Teams" className="teams">
        {teams.map((t) => (
          <button key={t.team_id} type="button" className="team" aria-pressed={t === sel.team} onClick={() => update({ team: t })}>
            <Kit teamId={t.team_id} size={46} />
            <b>{t.name}</b>
          </button>
        ))}
      </section>

      <section className="lineup" aria-label="Lineup preview">
        <div className="lineup-head">
          <div>
            <h2 className="display">{sel.team.name}</h2>
            <p className="muted">{formationLabel(sel.team, sel.formation)}, used in {games(current.n_matches)}</p>
          </div>
          <button type="button" className="btn primary" onClick={(e) => goTo("network", e.detail === 0)}>View passing network</button>
        </div>
        {error ? <ErrorNote error={error} retry={retry} />
          : <Pitch label={`${sel.team.name} lineup in a ${formationLabel(sel.team, sel.formation)}`} nodes={nodes} />}
        <div className="ftiles" role="group" aria-label="Formation">
          <FormationTiles team={sel.team} value={sel.formation} onPick={(formation) => update({ formation })} />
        </div>
      </section>
    </div>
  );
}
