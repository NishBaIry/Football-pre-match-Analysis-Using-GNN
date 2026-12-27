const ROLES = {
  gk: "Last line of defence and the first phase of build-up. Distributes from the back and sweeps behind the line.",
  fb: "Full-back. Locks down the flank defensively, then overlaps to stretch the pitch and deliver crosses.",
  cb: "Centre-back. Anchors the defensive line, wins duels and starts build-up with progressive passes.",
  wb: "Wing-back. Provides all the width on the flank, motoring box-to-box between defence and attack.",
  dm: "Holding midfielder. Screens the back line, breaks up play and recycles possession as the pivot.",
  wm: "Wide midfielder. Shuttles the touchline, linking defence and attack and supporting both boxes.",
  cm: "Central midfielder. The engine of the team, connecting defence to attack and dictating tempo.",
  wing: "Winger. Stretches the back line in wide areas, then cuts inside to create and finish.",
  am: "Attacking midfielder. The creative hub between the lines, threading the final ball to the forwards.",
  fw: "Forward. The end point of attacks, getting on the end of moves to finish chances.",
};

export function roleDescription(pid) {
  if (pid === 1) return ROLES.gk;
  if (pid === 2 || pid === 6) return ROLES.fb;
  if (pid <= 5) return ROLES.cb;
  if (pid <= 8) return ROLES.wb;
  if (pid <= 11) return ROLES.dm;
  if (pid === 12 || pid === 16) return ROLES.wm;
  if (pid <= 15) return ROLES.cm;
  if (pid === 17 || pid === 21) return ROLES.wing;
  if (pid <= 20) return ROLES.am;
  return ROLES.fw;
}

// Canonical position coords (mirrors dashboard/constants.py) for picker tiles.
export const POS_COORDS = {
  1: [6, 40], 2: [24, 64], 3: [24, 50], 4: [24, 40], 5: [24, 30], 6: [24, 16],
  7: [40, 70], 8: [40, 10], 9: [44, 52], 10: [44, 40], 11: [44, 28],
  12: [62, 67], 13: [60, 50], 14: [60, 40], 15: [60, 30], 16: [62, 13],
  17: [88, 66], 18: [78, 52], 19: [78, 40], 20: [78, 28], 21: [88, 14],
  22: [100, 50], 23: [104, 40], 24: [100, 30], 25: [92, 40],
};

export const C = {
  node: "#3b82f6", crit: "#fb7185", threat: "#fb923c", shared: "rgb(203, 213, 225)", build: "#a78bfa", ink: "#04121c",
  you: "rgb(34, 211, 238)", opp: "rgb(251, 113, 133)", away: "rgb(244, 114, 182)",
  good: "#34d399", bad: "#fb7185", even: "#fbbf24",
};

export const pct = (v) => `${Math.round(v * 100)}%`;
export const formationLabel = (team, code) => team.formations.find((f) => f.code === code)?.label ?? code;
export const games = (n) => `${n} ${n === 1 ? "game" : "games"}`;
