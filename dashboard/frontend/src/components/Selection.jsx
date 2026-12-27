import { useEffect, useId, useRef, useState } from "react";
import { POS_COORDS, formationLabel, games } from "../lib/roles.js";
import { Kit } from "./Kit.jsx";

export function Chevron() {
  return <svg className="chev" width="12" height="12" viewBox="0 0 12 12" aria-hidden="true"><path d="M2.500 4.500 6 8l3.500-3.500" fill="none" stroke="currentColor" strokeWidth="1.600" strokeLinecap="round" strokeLinejoin="round" /></svg>;
}

export function MiniPitch({ ids }) {
  return (
    <svg className="mini" viewBox="0 0 120 80" aria-hidden="true">
      <rect width="120" height="80" rx="4" fill="#0f3d24" />
      <path d="M60 0V80M0 20H16V60H0M120 20H104V60H120" fill="none" stroke="#fff" strokeOpacity=".26" strokeWidth="1" />
      {ids.map((id) => <circle key={id} cx={POS_COORDS[id][0]} cy={POS_COORDS[id][1]} r="4.600" fill="#22d3ee" />)}
    </svg>
  );
}

export function FormationTiles({ team, value, onPick }) {
  return team.formations.map((f) => (
    <button key={f.code} type="button" className="ftile" aria-pressed={f.code === value} onClick={() => onPick(f.code)}>
      <MiniPitch ids={f.position_ids} />
      <span className="ftile-row"><b>{f.label}</b><span>{games(f.n_matches)}</span></span>
    </button>
  ));
}

export function TeamPicker({ teams, team, onTeam, label }) {
  const id = useId();
  return (
    <div className="field team-field">
      <label htmlFor={id}>{label}</label>
      <div className="team-control">
        <Kit teamId={team.team_id} size={28} />
        <select id={id} value={team.team_id} onChange={(e) => onTeam(teams.find((t) => String(t.team_id) === e.target.value))}>
          {teams.map((t) => <option key={t.team_id} value={t.team_id}>{t.name}</option>)}
        </select>
        <Chevron />
      </div>
    </div>
  );
}

export function FormationPicker({ team, value, onPick }) {
  const [open, setOpen] = useState(false);
  const root = useRef(null);
  const trigger = useRef(null);
  const id = useId();

  useEffect(() => {
    if (!open) return;
    const away = (e) => { if (!root.current.contains(e.target)) setOpen(false); };
    const esc = (e) => { if (e.key === "Escape") { setOpen(false); trigger.current.focus(); } };
    document.addEventListener("pointerdown", away);
    document.addEventListener("keydown", esc);
    return () => { document.removeEventListener("pointerdown", away); document.removeEventListener("keydown", esc); };
  }, [open]);

  const current = team.formations.find((f) => f.code === value) || team.formations[0];
  return (
    <div className="field formation-field" ref={root}>
      <span className="field-label" id={`${id}l`}>Formation</span>
      <button ref={trigger} type="button" className="formation-current" aria-expanded={open} aria-labelledby={`${id}l ${id}b`} id={`${id}b`} onClick={() => setOpen(!open)}>
        <MiniPitch ids={current.position_ids} />
        <b>{formationLabel(team, value)}</b>
        <span className="muted">{games(current.n_matches)}</span>
        <Chevron />
      </button>
      <div className="popover" data-open={open} inert={!open}>
        <FormationTiles team={team} value={value} onPick={(code) => { onPick(code); setOpen(false); trigger.current.focus(); }} />
      </div>
    </div>
  );
}
