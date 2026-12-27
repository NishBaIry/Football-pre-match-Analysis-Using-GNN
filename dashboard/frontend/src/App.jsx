import { useEffect, useRef, useState } from "react";
import { motion } from "motion/react";
import { useApi } from "./lib/api.js";
import { TABS, VERSUS, useSelection } from "./lib/selection.js";
import { useReduced } from "./lib/media.js";
import { FormationPicker, TeamPicker } from "./components/Selection.jsx";
import { ErrorNote } from "./components/Bits.jsx";
import { TeamSelect } from "./views/TeamSelect.jsx";
import { GamePlan } from "./views/GamePlan.jsx";
import { Network } from "./views/Network.jsx";
import { Scout } from "./views/Scout.jsx";
import { Dominance } from "./views/Dominance.jsx";

const VIEWS = { teams: TeamSelect, gameplan: GamePlan, network: Network, scout: Scout, dominance: Dominance };

function Tabs({ tab, onTab, instant }) {
  const list = useRef(null);
  const onKeyDown = (e) => {
    const i = TABS.findIndex((t) => t.id === tab);
    const to = { ArrowRight: (i + 1) % TABS.length, ArrowLeft: (i + TABS.length - 1) % TABS.length, Home: 0, End: TABS.length - 1 }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    onTab(TABS[to].id, true);
    list.current.children[to].focus();
  };
  useEffect(() => {
    // On phones the tab row scrolls; keep the current tab in view.
    const el = list.current.querySelector("[aria-selected=true]");
    list.current.scrollTo({ left: el.offsetLeft - (list.current.clientWidth - el.offsetWidth) / 2 });
  }, [tab]);
  return (
    <div className="tabs" role="tablist" aria-label="Dashboard sections" ref={list} onKeyDown={onKeyDown}>
      {TABS.map((t) => (
        <button key={t.id} type="button" role="tab" id={`tab-${t.id}`} aria-selected={t.id === tab} aria-controls="view"
          tabIndex={t.id === tab ? 0 : -1}
          // detail is 0 when Enter or Space triggers the click
          onClick={(e) => onTab(t.id, e.detail === 0)}>
          {t.id === tab && (
            <motion.span layoutId="tab" className="tab-pill" transition={{ duration: instant ? 0 : 0.25, ease: [0.77, 0, 0.175, 1] }} />
          )}
          <span>{t.label}</span>
        </button>
      ))}
    </div>
  );
}

function Dashboard({ teams }) {
  const [sel, update] = useSelection(teams);
  const [flow, setFlow] = useState(true);
  const [instant, setInstant] = useState(false);
  const reduce = useReduced();
  const View = VIEWS[sel.tab];
  const versus = VERSUS.includes(sel.tab);

  useEffect(() => {
    document.title = `${TABS.find((t) => t.id === sel.tab).label} · ${sel.team.name} · Tactical Intelligence`;
  }, [sel.tab, sel.team]);

  const goTo = (tab, byKeyboard = false) => { setInstant(byKeyboard); update({ tab }); };

  return (
    <>
      <header className="topbar">
        <Tabs tab={sel.tab} onTab={goTo} instant={instant || reduce} />
      </header>

      <section className="selbar" aria-label="Selection">
        <TeamPicker teams={teams} team={sel.team} label={versus ? "Your team" : "Team"} onTeam={(team) => update({ team })} />
        <FormationPicker team={sel.team} value={sel.formation} onPick={(formation) => update({ formation })} />
        {versus && (
          <>
            <span className="vs">vs</span>
            <TeamPicker teams={teams} team={sel.opp} label="Opponent" onTeam={(opp) => update({ opp })} />
            <FormationPicker team={sel.opp} value={sel.oppFormation} onPick={(oppFormation) => update({ oppFormation })} />
          </>
        )}
        {sel.tab !== "teams" && <p className="basis">{sel.tab === "gameplan" ? "Prediction, based on 2015/16" : "2015/16 full season"}</p>}
      </section>

      <main id="view" key={sel.tab} role="tabpanel" aria-labelledby={`tab-${sel.tab}`} className={instant ? "view" : "view fade"}>
        <View sel={sel} teams={teams} update={update} goTo={goTo} flow={flow} setFlow={setFlow} />
      </main>
    </>
  );
}

export default function App() {
  const { data, error, retry } = useApi("/api/teams");
  if (error) return <main className="view"><ErrorNote error={error} retry={retry} /></main>;
  return data && <Dashboard teams={data} />;
}
