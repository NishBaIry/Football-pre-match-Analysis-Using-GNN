"use strict";

const SVGNS = "http://www.w3.org/2000/svg";

// Canonical position coords (mirrors phase2/dashboard/constants.py) for picker tiles.
const POS_COORDS = {
  1:[6,40], 2:[24,16], 3:[24,30], 4:[24,40], 5:[24,50], 6:[24,64],
  7:[40,10], 8:[40,70], 9:[44,28], 10:[44,40], 11:[44,52],
  12:[62,13], 13:[60,30], 14:[60,40], 15:[60,50], 16:[62,67],
  17:[88,14], 18:[78,28], 19:[78,40], 20:[78,52], 21:[88,66],
  22:[100,30], 23:[104,40], 24:[100,50], 25:[92,40],
};

const EDGE_STOPS = [[43,58,103],[34,211,238],[251,191,36],[255,61,0]];

const EASE = "cubic-bezier(.2,.8,.2,1)";

// Node fills / accents (kept in sync with the CSS palette)
const C = {
  node: "#3b82f6", crit: "#fb7185", threat: "#fb923c",
  ha: "#64748b", you: "#22d3ee", opp: "#fb7185",
  zoneA: "#34d399", zoneB: "#fb7185", contested: "#fbbf24",
};

// ---- small DOM/SVG helpers ----
const $ = (id) => document.getElementById(id);
function sv(tag, attrs = {}) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  return e;
}
function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }

// Keep only the strongest k edges so the pitch stays readable.
function topEdges(edges, k) {
  return [...edges].sort((a, b) => b.weight - a.weight).slice(0, k);
}

function edgeColor(t) {
  t = clamp(t, 0, 1);
  const seg = t * (EDGE_STOPS.length - 1);
  const i = Math.floor(seg), f = seg - i;
  const a = EDGE_STOPS[i], b = EDGE_STOPS[Math.min(i + 1, EDGE_STOPS.length - 1)];
  const c = a.map((av, k) => Math.round(av + (b[k] - av) * f));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

// ---- position role descriptions (shown in the on-pitch hover card) ----
function roleDescription(pid) {
  const D = {
    gk:   "Last line of defence and the first phase of build-up — distributes from the back and sweeps behind the line.",
    fb:   "Full-back — locks down the flank defensively, then overlaps to stretch the pitch and deliver crosses.",
    cb:   "Centre-back — anchors the defensive line, wins duels and starts build-up with progressive passes.",
    wb:   "Wing-back — provides all the width on the flank, motoring box-to-box between defence and attack.",
    dm:   "Holding midfielder — screens the back line, breaks up play and recycles possession as the pivot.",
    wm:   "Wide midfielder — shuttles the touchline, linking defence and attack and supporting both boxes.",
    cm:   "Central midfielder — the engine of the team, connecting defence to attack and dictating tempo.",
    wing: "Winger — stretches the back line in wide areas, then cuts inside to create and finish.",
    am:   "Attacking midfielder — the creative hub between the lines, threading the final ball to the forwards.",
    fw:   "Forward — the terminal node of attacks: gets on the end of moves to finish chances.",
  };
  if (pid === 1) return D.gk;
  if (pid === 2 || pid === 6) return D.fb;
  if (pid >= 3 && pid <= 5) return D.cb;
  if (pid === 7 || pid === 8) return D.wb;
  if (pid >= 9 && pid <= 11) return D.dm;
  if (pid === 12 || pid === 16) return D.wm;
  if (pid >= 13 && pid <= 15) return D.cm;
  if (pid === 17 || pid === 21) return D.wing;
  if (pid >= 18 && pid <= 20) return D.am;
  if (pid >= 22 && pid <= 25) return D.fw;
  return "Outfield player contributing to the team's shape and passing structure.";
}

// ---- state ----
const A = { team: null, formation: null };
const B = { team: null, formation: null };
let TEAMS = [];
let TAB = "network";
let VENUE = "both";   // Passing Network venue filter: both | home | away | compare

// ---- pitch ----
function drawPitch(root) {
  while (root.firstChild) root.removeChild(root.firstChild);
  const L = { stroke: "rgba(255,255,255,0.5)", "stroke-width": 0.3, fill: "none" };
  root.appendChild(sv("rect", { x: 0, y: 0, width: 120, height: 80, rx: 1.5, fill: "#0f3d24" }));
  // mowing stripes
  for (let i = 0; i < 6; i++) {
    root.appendChild(sv("rect", { x: i * 20, y: 0, width: 20, height: 80,
      fill: i % 2 ? "#124a2a" : "#0f3f24" }));
  }
  root.appendChild(sv("rect", { x: 0, y: 0, width: 120, height: 80, rx: 1.5, ...L }));
  root.appendChild(sv("line", { x1: 60, y1: 0, x2: 60, y2: 80, ...L }));
  root.appendChild(sv("circle", { cx: 60, cy: 40, r: 9.15, ...L }));
  root.appendChild(sv("circle", { cx: 60, cy: 40, r: 0.6, fill: "rgba(255,255,255,0.5)" }));
  // penalty + 6-yard boxes both ends
  root.appendChild(sv("rect", { x: 0, y: 18, width: 18, height: 44, ...L }));
  root.appendChild(sv("rect", { x: 102, y: 18, width: 18, height: 44, ...L }));
  root.appendChild(sv("rect", { x: 0, y: 30, width: 6, height: 20, ...L }));
  root.appendChild(sv("rect", { x: 114, y: 30, width: 6, height: 20, ...L }));
  // goals
  root.appendChild(sv("rect", { x: -1.2, y: 36, width: 1.2, height: 8, ...L }));
  root.appendChild(sv("rect", { x: 120, y: 36, width: 1.2, height: 8, ...L }));
}

function curvedPath(x1, y1, x2, y2) {
  const dx = x2 - x1, dy = y2 - y1;
  const len = Math.hypot(dx, dy) || 1;
  const px = -dy / len, py = dx / len;        // perpendicular (sign depends on direction)
  const off = len * 0.10;
  const cx = (x1 + x2) / 2 + px * off, cy = (y1 + y2) / 2 + py * off;
  return `M ${x1} ${y1} Q ${cx} ${cy} ${x2} ${y2}`;
}

function drawEdge(root, n1, n2, color, width, opacity, mirror = false) {
  const x1 = mirror ? 120 - n1.x : n1.x, x2 = mirror ? 120 - n2.x : n2.x;
  root.appendChild(sv("path", {
    class: "edge",
    d: curvedPath(x1, n1.y, x2, n2.y),
    stroke: color, "stroke-width": width, fill: "none",
    opacity, "stroke-linecap": "round",
  }));
}

function drawNode(root, n, { fill, mirror = false, label = true }) {
  const x = mirror ? 120 - n.x : n.x;
  const r = 1.8 + (n.importance || 0.4) * 2.8;
  if (n.is_critical && !mirror) {
    root.appendChild(sv("circle", { class: "halo", cx: x, cy: n.y, r: r + 1.1, fill: "none",
      stroke: C.crit, "stroke-width": 0.5, opacity: 0.8 }));
  }
  // orange man-mark halo for goal threats -- distinct from the red "press" ring
  if (n.is_threat && !mirror) {
    root.appendChild(sv("circle", { class: "halo", cx: x, cy: n.y, r: r + 2.0, fill: "none",
      stroke: C.threat, "stroke-width": 0.6, opacity: 0.9, "stroke-dasharray": "1.4 1.2" }));
  }
  const c = sv("circle", { class: "node-dot", cx: x, cy: n.y, r,
    fill: n.is_critical && !mirror ? C.crit : (n.is_threat && !mirror ? C.threat : fill),
    stroke: "rgba(255,255,255,0.9)", "stroke-width": 0.35 });
  c.style.animationDelay = `${0.08 + (n.idx || 0) * 0.02}s`;
  c.addEventListener("mouseenter", (e) => showCard(e, n));
  c.addEventListener("mousemove", positionCard);
  c.addEventListener("mouseleave", hideCard);
  root.appendChild(c);
  if (label) {
    // position abbreviation inside the node
    const t = sv("text", { x, y: n.y + 0.9, "text-anchor": "middle",
      "font-size": 2.2, fill: "#fff", "font-weight": 700, "pointer-events": "none" });
    t.textContent = n.abbr;
    root.appendChild(t);
    // player surname below the node (dark outline for legibility over the pitch)
    if (n.player) {
      const p = sv("text", { x, y: n.y + r + 3, "text-anchor": "middle",
        "font-size": 2.9, fill: "#fff", "font-weight": 700, "pointer-events": "none",
        stroke: "rgba(0,0,0,0.65)", "stroke-width": 0.6, "paint-order": "stroke" });
      p.textContent = n.player;
      root.appendChild(p);
    }
  }
}

function drawZone(root, z, fill, opacity) {
  root.appendChild(sv("rect", { x: z.x0, y: z.y0, width: z.x1 - z.x0, height: z.y1 - z.y0,
    fill, opacity, stroke: "rgba(255,255,255,0.12)", "stroke-width": 0.2 }));
}

// ---- rich on-pitch hover card ----
function hcRow(k, v) { return `<div class="hc-row"><span>${k}</span><span>${v}</span></div>`; }

function nodeCardHTML(n) {
  const pills = [];
  if (n.is_critical) pills.push('<span class="pill press">Key position · press</span>');
  if (n.is_threat) pills.push('<span class="pill mark">Goal threat · man-mark</span>');
  const rows = [];
  if (n.importance != null) rows.push(hcRow("Involvement", Math.round(n.importance * 100) + "%"));
  if (n.open_play_goals) rows.push(hcRow("Open-play goals", n.open_play_goals));
  if (n.xg) rows.push(hcRow("Expected goals (xG)", n.xg));
  return `
    <div class="hc-head">
      <div class="hc-abbr">${n.abbr}</div>
      <div>
        <div class="hc-title">${n.player || n.name}</div>
        <div class="hc-sub">${n.player ? n.name : "Position role"}</div>
      </div>
    </div>
    <p class="hc-desc">${roleDescription(n.pos_id)}</p>
    ${pills.length ? `<div class="hc-pills">${pills.join("")}</div>` : ""}
    ${rows.length ? `<div class="hc-stats">${rows.join("")}</div>` : ""}`;
}

function showCard(e, n) {
  const card = $("hovercard");
  if (!card) return;
  card.innerHTML = nodeCardHTML(n);
  card.classList.remove("hidden");
  positionCard(e);
}
function positionCard(e) {
  const card = $("hovercard");
  if (!card || card.classList.contains("hidden")) return;
  const stage = document.querySelector(".pitch-stage");
  const r = stage.getBoundingClientRect();
  const cw = card.offsetWidth, ch = card.offsetHeight;
  let x = e.clientX - r.left - cw / 2;
  let y = e.clientY - r.top - ch - 16;
  x = clamp(x, 6, r.width - cw - 6);
  y = clamp(y, 6, r.height - ch - 6);
  card.style.left = `${x}px`;
  card.style.top = `${y}px`;
}
function hideCard() { const c = $("hovercard"); if (c) c.classList.add("hidden"); }

// ---- entrance animations ----
function enter(el) { el.classList.remove("enter"); void el.offsetWidth; el.classList.add("enter"); }

// Draw the passing links in with a staggered "trace" effect.
function animatePitch(svg) {
  svg.querySelectorAll("path.edge").forEach((p, i) => {
    const len = p.getTotalLength();
    p.style.strokeDasharray = len;
    p.style.strokeDashoffset = len;
    p.style.transition = "none";
    p.getBoundingClientRect();           // force reflow so the reset takes hold
    p.style.transition = `stroke-dashoffset .6s ${EASE} ${Math.min(i * 0.02, 0.5)}s`;
    requestAnimationFrame(() => { p.style.strokeDashoffset = "0"; });
  });
}

// ---- renders ----
function fLabel(team, code) {
  const f = team.formations.find((x) => x.code === code);
  return f ? f.label : code;
}
function setPitchHead() {
  const t = $("pitchTitle"), g = $("pitchTag");
  if (TAB === "dominance") {
    t.textContent = `${A.team.name} vs ${B.team.name}`;
    g.textContent = `Dominance map · ${fLabel(A.team, A.formation)} vs ${fLabel(B.team, B.formation)}`;
  } else if (TAB === "counterpress") {
    t.textContent = A.team.name;
    g.textContent = "Counter-press windows";
  } else {
    t.textContent = A.team.name;
    const vlabel = { both: "Passing network", home: "Home network",
      away: "Away network", compare: "Home vs Away" }[VENUE];
    g.textContent = `${vlabel} · ${fLabel(A.team, A.formation)}`;
  }
}

async function render() {
  const svg = $("pitch");
  hideCard();
  setPitchHead();
  $("insight").innerHTML = '<div class="loading">Loading</div>';
  try {
    if (TAB === "network") await renderNetwork(svg);
    else if (TAB === "dominance") await renderDominance(svg);
    else if (TAB === "counterpress") await renderCounterpress(svg);
    enter(document.querySelector(".pitch-wrap"));
    enter($("insight"));
    animatePitch(svg);
  } catch (err) {
    $("insight").innerHTML = `<div class="loading">${err.message}</div>`;
  }
}

// Pull one venue's network out of the tagged home/away edge list, re-keying the
// per-venue weight onto `weight` so it renders like any other weighted network.
function venueEdges(homeAway, key) {
  return homeAway
    .filter((e) => e[key] > 0)
    .map((e) => ({ src_idx: e.src_idx, dst_idx: e.dst_idx, weight: e[key] }));
}

// Compare view (old Home-vs-Away overlay): a few shared links for context (thin,
// faint), then ALL the venue-specific links on top -- those differences are the point.
function drawCompareEdges(svg, homeAway, byIdx) {
  const COL = { home_only: C.you, away_only: "#f472b6", shared: C.ha };
  const maxW = Math.max(...homeAway.map((e) => e.weight), 0.001);
  const shown = [
    ...topEdges(homeAway.filter((e) => e.tag === "shared"), 8),
    ...homeAway.filter((e) => e.tag !== "shared"),
  ];
  shown.forEach((e) => {
    const t = e.weight / maxW;
    drawEdge(svg, byIdx[e.src_idx], byIdx[e.dst_idx], COL[e.tag],
      e.tag === "shared" ? 0.5 : 0.6 + t * 1.8,
      e.tag === "shared" ? 0.3 : 0.9);
  });
}

async function renderNetwork(svg) {
  const d = await api(`/api/network/${A.team.team_id}/${A.formation}`);
  drawPitch(svg);
  const byIdx = Object.fromEntries(d.nodes.map((n) => [n.idx, n]));

  if (VENUE === "compare") {
    drawCompareEdges(svg, d.home_away, byIdx);
  } else {
    // both / home / away all render as one weighted network, just from a
    // different edge set. Nodes stay season-wide (see fill below).
    const edgeSet = VENUE === "home" ? venueEdges(d.home_away, "home_weight")
      : VENUE === "away" ? venueEdges(d.home_away, "away_weight")
      : d.edges;
    const edges = topEdges(edgeSet, 16);
    const maxW = Math.max(...edges.map((e) => e.weight), 0.001);
    edges.forEach((e) => {
      const t = e.weight / maxW;
      drawEdge(svg, byIdx[e.src_idx], byIdx[e.dst_idx], edgeColor(t), 0.4 + t * 2.2, 0.55 + t * 0.45);
    });
  }
  // Node markers (size = involvement, press ring, man-mark halo, GNN style) are
  // season-wide identity, unaffected by the venue filter -- only edges change.
  d.nodes.forEach((n) => drawNode(svg, n, { fill: VENUE === "compare" ? C.ha : C.node }));

  const p = d.predicted_style;
  const probs = Object.entries(p.probs).map(([k, v]) =>
    `<div class="probrow"><span>${k}</span><span>${Math.round(v * 100)}%</span></div>
     <div class="probbar"><i style="width:${Math.round(v * 100)}%"></i></div>`).join("");
  const crit = d.nodes.filter((n) => n.is_critical)
    .map((n) => `<li><span class="dot crit"></span>${n.name}</li>`).join("");
  const threats = d.nodes.filter((n) => n.is_threat)
    .sort((a, b) => b.threat_score - a.threat_score)
    .map((n) => `<li><span class="dot threat"></span>${n.name}`
      + `<span class="sub">${n.open_play_goals} goals · ${n.xg} xG</span></li>`).join("");

  const venueNote = {
    both: `Combined passing network across all ${d.n_matches} matches.`,
    home: `Home passing network only (${d.n_home} matches). Node markers stay season-wide.`,
    away: `Away passing network only (${d.n_away} matches). Node markers stay season-wide.`,
    compare: `Home (${d.n_home}) vs away (${d.n_away}) links overlaid — cyan = home only, pink = away only, grey = both.`,
  }[VENUE];

  let compareCounts = "";
  if (VENUE === "compare") {
    const counts = { home_only: 0, away_only: 0, shared: 0 };
    d.home_away.forEach((e) => counts[e.tag]++);
    compareCounts = statRow("Home-only links", counts.home_only)
      + statRow("Away-only links", counts.away_only)
      + statRow("Shared links", counts.shared);
  }

  $("insight").innerHTML = `
    <h2>${d.team_name} · ${d.formation_label}</h2>
    <div class="badge">${p.label}<span class="conf">${Math.round(p.confidence * 100)}% confident</span></div>
    <p class="insight-text">${d.insight}</p>
    <p class="insight-text" style="font-size:12px;border-left-color:var(--muted)">${venueNote}</p>
    ${compareCounts}
    <h2>Key positions to neutralize</h2>
    <ul class="key-list">${crit || "<li>—</li>"}</ul>
    <h2 style="margin-top:18px">Primary goal threats — man-mark</h2>
    <ul class="key-list">${threats || "<li>—</li>"}</ul>
    <h2 style="margin-top:18px">Style probabilities (GNN)</h2>
    ${probs}
    <h2 style="margin-top:18px">Season averages (${d.n_matches} matches)</h2>
    ${statRow("Passes / match", d.match_stats.total_passes)}
    ${statRow("Completion", pct(d.match_stats.completion_pct))}
    ${statRow("Avg pass length", d.match_stats.avg_pass_length + " yd")}
    ${statRow("Def-third touches", pct(d.match_stats.defensive_third_touch_pct))}`;
  setLegend("network");
}

async function renderDominance(svg) {
  const d = await api(`/api/dominance?team_a=${A.team.team_id}&form_a=${A.formation}` +
    `&team_b=${B.team.team_id}&form_b=${B.formation}`);
  drawPitch(svg);
  const ZC = { a: C.zoneA, b: C.zoneB, contested: C.contested };
  d.zones.forEach((z) => drawZone(svg, z, ZC[z.owner], 0.22));

  const drawNet = (net, color, mirror) => {
    const edges = topEdges(net.edges, 9);
    const maxW = Math.max(...edges.map((e) => e.weight), 0.001);
    const byIdx = Object.fromEntries(net.nodes.map((n) => [n.idx, n]));
    edges.forEach((e) => {
      const t = e.weight / maxW;
      drawEdge(svg, byIdx[e.src_idx], byIdx[e.dst_idx], color, 0.4 + t * 1.4, 0.7, mirror);
    });
    net.nodes.forEach((n) => drawNode(svg, n, { fill: color, mirror, label: false }));
  };
  drawNet(d.team_a, C.you, false);
  drawNet(d.team_b, C.opp, true);

  const own = { a: 0, b: 0, contested: 0 };
  d.zones.forEach((z) => own[z.owner]++);
  $("insight").innerHTML = `
    <h2>Dominance map</h2>
    <p class="insight-text"><b style="color:${C.you}">${d.team_a.name}</b> (attacking →) vs
      <b style="color:${C.opp}">${d.team_b.name}</b> (← mirrored). Green = your zones of control,
      red = theirs, yellow = contested.</p>
    ${statRow("Your zones", own.a)}
    ${statRow("Their zones", own.b)}
    ${statRow("Contested", own.contested)}`;
  setLegend("dominance");
}

async function renderCounterpress(svg) {
  const d = await api(`/api/counterpress/${A.team.team_id}`);
  drawPitch(svg);
  const ZC = { press: C.zoneA, avoid: C.zoneB, neutral: C.contested, none: "transparent" };
  d.zones.forEach((z) => {
    drawZone(svg, z, ZC[z.press], z.press === "none" ? 0 : 0.42);
    if (z.avg_settle != null) {
      const t = sv("text", { x: (z.x0 + z.x1) / 2, y: (z.y0 + z.y1) / 2 + 1,
        "text-anchor": "middle", "font-size": 3.4, fill: "#fff", "font-weight": 700,
        "pointer-events": "none" });
      t.textContent = `${z.avg_settle}s`;
      svg.appendChild(t);
    }
  });

  const press = d.zones.filter((z) => z.press === "press").length;
  $("insight").innerHTML = `
    <h2>${d.name} · Counter-press windows</h2>
    <p class="insight-text">Average time ${d.name} take to make their first pass after winning
      the ball, by zone (median ${d.median_settle}s). <b style="color:${C.zoneA}">Green</b> = slow to
      settle → press here; <b style="color:${C.zoneB}">red</b> = fast → don't bother.</p>
    ${statRow("Press zones", press)}
    ${statRow("Median settle", d.median_settle + "s")}
    <p class="insight-text" style="margin-top:12px;font-size:12px;border-left-color:var(--muted)">
      Attacking direction → (left to right).</p>`;
  setLegend("counterpress");
}

// ---- insight helpers ----
function statRow(k, v) { return `<div class="stat-row"><span>${k}</span><span>${v}</span></div>`; }
function pct(v) { return Math.round(v * 100) + "%"; }

function setLegend(tab) {
  const L = $("legend");
  if (tab === "network" && VENUE === "compare") {
    L.innerHTML = `<h3>Edges</h3>
      <div class="row"><span class="swatch" style="background:${C.you}"></span> home only</div>
      <div class="row"><span class="swatch" style="background:#f472b6"></span> away only</div>
      <div class="row"><span class="swatch" style="background:${C.ha}"></span> both</div>
      <div class="row" style="margin-top:12px"><span class="dot crit"></span> critical position — press</div>
      <div class="row"><span class="dot threat"></span> goal threat — man-mark</div>`;
  } else if (tab === "network") {
    L.innerHTML = `<h3>Strongest pass links</h3>
      <div class="gradient-bar"></div>
      <div class="gradient-labels"><span>less</span><span>more</span></div>
      <div class="row" style="margin-top:12px"><span class="dot crit"></span> critical position — press</div>
      <div class="row"><span class="dot threat"></span> goal threat — man-mark</div>
      <div class="row"><span class="swatch" style="background:${C.node}"></span> node size = involvement</div>
      <div class="row" style="margin-top:6px;font-size:11px">Only the top links are drawn to keep it readable.</div>`;
  } else if (tab === "dominance") {
    L.innerHTML = `<h3>Zones</h3>
      <div class="row"><span class="swatch" style="background:${C.zoneA}"></span> your control</div>
      <div class="row"><span class="swatch" style="background:${C.zoneB}"></span> their control</div>
      <div class="row"><span class="swatch" style="background:${C.contested}"></span> contested</div>
      <h3 style="margin-top:12px">Networks</h3>
      <div class="row"><span class="swatch" style="background:${C.you}"></span> you</div>
      <div class="row"><span class="swatch" style="background:${C.opp}"></span> opponent</div>`;
  } else {
    L.innerHTML = `<h3>Press map</h3>
      <div class="row"><span class="swatch" style="background:${C.zoneA}"></span> press here (slow)</div>
      <div class="row"><span class="swatch" style="background:${C.contested}"></span> neutral</div>
      <div class="row"><span class="swatch" style="background:${C.zoneB}"></span> avoid (fast)</div>`;
  }
}

// ---- API ----
async function api(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `Request failed (${r.status})`);
  return r.json();
}

// ---- mini pitch for formation tiles ----
function miniPitch(positionIds, w, h) {
  const s = sv("svg", { viewBox: "0 0 120 80", class: "mini", width: w, height: h });
  s.appendChild(sv("rect", { x: 0, y: 0, width: 120, height: 80, rx: 4, fill: "#0f3d24" }));
  s.appendChild(sv("line", { x1: 60, y1: 0, x2: 60, y2: 80, stroke: "rgba(255,255,255,0.28)", "stroke-width": 0.6 }));
  positionIds.forEach((pid) => {
    const c = POS_COORDS[pid] || [60, 40];
    s.appendChild(sv("circle", { cx: c[0], cy: c[1], r: 4.5, fill: "#22d3ee" }));
  });
  return s;
}

// ---- formation picker (FIFA-style) ----
function refreshFormationPicker(side) {
  const st = side === "A" ? A : B;
  const btn = $(side === "A" ? "formationCurrent" : "formationCurrentB");
  const pop = $(side === "A" ? "formationPopover" : "formationPopoverB");
  const fObj = st.team.formations.find((f) => f.code === st.formation) || st.team.formations[0];

  btn.innerHTML = "";
  btn.appendChild(miniPitch(fObj.position_ids, 46, 30));
  const name = document.createElement("span"); name.className = "fname"; name.textContent = fObj.label;
  const meta = document.createElement("span"); meta.className = "fmeta"; meta.textContent = `${fObj.n_matches} games`;
  btn.appendChild(name); btn.appendChild(meta);

  pop.innerHTML = "";
  st.team.formations.forEach((f) => {
    const tile = document.createElement("div");
    tile.className = "formation-tile" + (f.code === st.formation ? " selected" : "");
    tile.appendChild(miniPitch(f.position_ids, 110, 66));
    const lbl = document.createElement("div"); lbl.className = "label"; lbl.textContent = f.label;
    const m = document.createElement("div"); m.className = "meta"; m.textContent = `${f.n_matches} games`;
    tile.appendChild(lbl); tile.appendChild(m);
    tile.addEventListener("click", (e) => {
      e.stopPropagation();
      st.formation = f.code;
      pop.classList.add("hidden");
      refreshFormationPicker(side);
      render();
    });
    pop.appendChild(tile);
  });
}

// ---- selectors / tabs wiring ----
function populateTeamSelect(sel, selectedId) {
  sel.innerHTML = "";
  TEAMS.forEach((t) => {
    const o = document.createElement("option");
    o.value = t.team_id; o.textContent = t.name;
    if (t.team_id === selectedId) o.selected = true;
    sel.appendChild(o);
  });
}

function positionIndicator() {
  const active = document.querySelector(".tab.active");
  const ind = $("tabIndicator");
  if (!active || !ind) return;
  ind.style.width = `${active.offsetWidth}px`;
  ind.style.transform = `translateX(${active.offsetLeft - 5}px)`;
}

function wire() {
  $("teamSelect").addEventListener("change", (e) => {
    A.team = TEAMS.find((t) => String(t.team_id) === e.target.value);
    A.formation = A.team.formations[0].code;
    refreshFormationPicker("A");
    render();
  });
  $("teamSelectB").addEventListener("change", (e) => {
    B.team = TEAMS.find((t) => String(t.team_id) === e.target.value);
    B.formation = B.team.formations[0].code;
    refreshFormationPicker("B");
    render();
  });
  $("formationCurrent").addEventListener("click", (e) => {
    e.stopPropagation(); togglePopover($("formationPopover"));
  });
  $("formationCurrentB").addEventListener("click", (e) => {
    e.stopPropagation(); togglePopover($("formationPopoverB"));
  });
  document.addEventListener("click", () => {
    $("formationPopover").classList.add("hidden");
    $("formationPopoverB").classList.add("hidden");
  });

  document.querySelectorAll("#venueSeg .seg").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#venueSeg .seg").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      VENUE = b.dataset.venue;
      render();
    });
  });

  document.querySelectorAll(".tab").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      positionIndicator();
      TAB = b.dataset.tab;
      $("opponentControls").classList.toggle("hidden", TAB !== "dominance");
      $("venueControl").classList.toggle("hidden", TAB !== "network");
      $("teamLabelA").textContent = TAB === "dominance" ? "Your team" : "Team";
      render();
    });
  });

  window.addEventListener("resize", positionIndicator);
}
function togglePopover(pop) {
  const wasHidden = pop.classList.contains("hidden");
  $("formationPopover").classList.add("hidden");
  $("formationPopoverB").classList.add("hidden");
  if (wasHidden) pop.classList.remove("hidden");
}

async function init() {
  TEAMS = await api("/api/teams");
  A.team = TEAMS[0]; A.formation = A.team.formations[0].code;
  B.team = TEAMS[1] || TEAMS[0]; B.formation = B.team.formations[0].code;
  populateTeamSelect($("teamSelect"), A.team.team_id);
  populateTeamSelect($("teamSelectB"), B.team.team_id);
  refreshFormationPicker("A");
  refreshFormationPicker("B");
  wire();
  positionIndicator();
  render();
}

init();
