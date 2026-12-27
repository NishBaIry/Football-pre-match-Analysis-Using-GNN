import { useCallback, useEffect, useState } from "react";

export const TABS = [
  { id: "teams", label: "Team Select" },
  { id: "gameplan", label: "Game Plan" },
  { id: "network", label: "Passing Network" },
  { id: "scout", label: "Scout Report" },
  { id: "dominance", label: "Dominance" },
];
export const VERSUS = ["gameplan", "dominance"];   // tabs that compare two teams
const VENUES = ["both", "home", "away", "compare"];

const pickTeam = (teams, id, fallback) =>
  teams.find((t) => String(t.team_id) === id) || fallback;
const pickFormation = (team, code) =>
  (team.formations.find((f) => f.code === code) || team.formations[0]).code;

// The hash holds the whole selection (#/network?team=220&f=433), so reload,
// back/forward and shared links all restore the same view.
function read(teams) {
  const [path, query] = window.location.hash.replace(/^#\/?/, "").split("?");
  const q = new URLSearchParams(query);
  const team = pickTeam(teams, q.get("team"), teams[0]);
  const opp = pickTeam(teams, q.get("opp"), teams[1] || teams[0]);
  return {
    tab: TABS.some((t) => t.id === path) ? path : "teams",
    team, formation: pickFormation(team, q.get("f")),
    opp, oppFormation: pickFormation(opp, q.get("of")),
    venue: VENUES.includes(q.get("venue")) ? q.get("venue") : "both",
    at: q.get("at") === "away" ? "away" : "home",
    side: q.get("side") === "you" ? "you" : "opponent",
  };
}

function write(s) {
  const q = new URLSearchParams({ team: s.team.team_id, f: s.formation });
  if (s.venue !== "both") q.set("venue", s.venue);
  if (VERSUS.includes(s.tab)) { q.set("opp", s.opp.team_id); q.set("of", s.oppFormation); }
  if (s.tab === "gameplan") { q.set("at", s.at); q.set("side", s.side); }
  return `#/${s.tab}?${q}`;
}

export function useSelection(teams) {
  const [sel, setSel] = useState(() => read(teams));

  useEffect(() => {
    // Keep the opponent when the URL omits it (only the versus tabs write it).
    const sync = () => setSel((prev) => {
      const next = read(teams);
      return window.location.hash.includes("opp=")
        ? next : { ...next, opp: prev.opp, oppFormation: prev.oppFormation };
    });
    window.addEventListener("popstate", sync);
    return () => window.removeEventListener("popstate", sync);
  }, [teams]);

  const update = useCallback((patch) => {
    const next = { ...sel, ...patch };
    if (patch.team && !patch.formation) next.formation = patch.team.formations[0].code;
    if (patch.opp && !patch.oppFormation) next.oppFormation = patch.opp.formations[0].code;
    // Tabs are places (new history entry); selections are adjustments (replace).
    const method = next.tab !== sel.tab ? "pushState" : "replaceState";
    window.history[method](null, "", write(next));
    setSel(next);
  }, [sel]);

  return [sel, update];
}
