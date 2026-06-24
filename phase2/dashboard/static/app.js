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

const EDGE_STOPS = [[43,58,103],[0,229,255],[255,234,0],[255,61,0]];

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

// ---- state ----
const A = { team: null, formation: null };
const B = { team: null, formation: null };
let TEAMS = [];
let TAB = "network";

// ---- pitch ----
function drawPitch(root) {
  while (root.firstChild) root.removeChild(root.firstChild);
  const L = { stroke: "rgba(255,255,255,0.45)", "stroke-width": 0.3, fill: "none" };
  root.appendChild(sv("rect", { x: 0, y: 0, width: 120, height: 80, rx: 1, fill: "#123a22" }));
  root.appendChild(sv("rect", { x: 0, y: 0, width: 120, height: 80, ...L }));
  root.appendChild(sv("line", { x1: 60, y1: 0, x2: 60, y2: 80, ...L }));
  root.appendChild(sv("circle", { cx: 60, cy: 40, r: 9.15, ...L }));
  root.appendChild(sv("circle", { cx: 60, cy: 40, r: 0.6, fill: "rgba(255,255,255,0.45)" }));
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
    d: curvedPath(x1, n1.y, x2, n2.y),
    stroke: color, "stroke-width": width, fill: "none",
    opacity, "stroke-linecap": "round",
  }));
}

function drawNode(root, n, { fill, mirror = false, label = true }) {
  const x = mirror ? 120 - n.x : n.x;
  const r = 1.8 + (n.importance || 0.4) * 2.8;
  if (n.is_critical && !mirror) {
    root.appendChild(sv("circle", { cx: x, cy: n.y, r: r + 1.1, fill: "none",
      stroke: "#ff1744", "stroke-width": 0.5, opacity: 0.7 }));
  }
  const c = sv("circle", { cx: x, cy: n.y, r,
    fill: n.is_critical && !mirror ? "#ff1744" : fill,
    stroke: "rgba(255,255,255,0.85)", "stroke-width": 0.35 });
  c.style.cursor = "pointer";
  const tip = `${n.player ? n.player + " · " : ""}${n.name}${n.is_critical ? " · key position" : ""}`;
  c.addEventListener("mousemove", (e) => showTip(e, tip));
  c.addEventListener("mouseleave", hideTip);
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

// ---- tooltip ----
function showTip(e, text) {
  const tip = $("tooltip"), wrap = document.querySelector(".pitch-wrap");
  const rect = wrap.getBoundingClientRect();
  tip.textContent = text;
  tip.style.left = `${e.clientX - rect.left}px`;
  tip.style.top = `${e.clientY - rect.top}px`;
  tip.classList.remove("hidden");
}
function hideTip() { $("tooltip").classList.add("hidden"); }

// ---- renders ----
async function render() {
  const svg = $("pitch");
  $("insight").innerHTML = '<div class="loading">Loading…</div>';
  try {
    if (TAB === "network") await renderNetwork(svg);
    else if (TAB === "homeaway") await renderHomeAway(svg);
    else if (TAB === "dominance") await renderDominance(svg);
    else if (TAB === "counterpress") await renderCounterpress(svg);
  } catch (err) {
    $("insight").innerHTML = `<div class="loading">${err.message}</div>`;
  }
}

async function renderNetwork(svg) {
  const d = await api(`/api/network/${A.team.team_id}/${A.formation}`);
  drawPitch(svg);
  const edges = topEdges(d.edges, 16);
  const maxW = Math.max(...edges.map((e) => e.weight), 0.001);
  const byIdx = Object.fromEntries(d.nodes.map((n) => [n.idx, n]));
  edges.forEach((e) => {
    const t = e.weight / maxW;
    drawEdge(svg, byIdx[e.src_idx], byIdx[e.dst_idx], edgeColor(t), 0.4 + t * 2.2, 0.55 + t * 0.45);
  });
  d.nodes.forEach((n) => drawNode(svg, n, { fill: "#1e88e5" }));

  const p = d.predicted_style;
  const probs = Object.entries(p.probs).map(([k, v]) =>
    `<div class="stat-row"><span>${k}</span><span>${Math.round(v * 100)}%</span></div>
     <div class="probbar"><i style="width:${Math.round(v * 100)}%"></i></div>`).join("");
  const crit = d.nodes.filter((n) => n.is_critical)
    .map((n) => `<li><span class="dot crit"></span>${n.name}</li>`).join("");
  $("insight").innerHTML = `
    <h2>${d.team_name} · ${d.formation_label}</h2>
    <div class="badge">${p.label}<span class="conf">${Math.round(p.confidence * 100)}% confident</span></div>
    <p class="insight-text">${d.insight}</p>
    <h2>Key positions to neutralize</h2>
    <ul class="key-list">${crit || "<li>—</li>"}</ul>
    <h2 style="margin-top:16px">Style probabilities (GNN)</h2>
    ${probs}
    <h2 style="margin-top:16px">Season averages (${d.n_matches} matches)</h2>
    ${statRow("Passes / match", d.match_stats.total_passes)}
    ${statRow("Completion", pct(d.match_stats.completion_pct))}
    ${statRow("Avg pass length", d.match_stats.avg_pass_length + " yd")}
    ${statRow("Def-third touches", pct(d.match_stats.defensive_third_touch_pct))}`;
  setLegend("network");
}

async function renderHomeAway(svg) {
  const d = await api(`/api/home-away/${A.team.team_id}/${A.formation}`);
  drawPitch(svg);
  const byIdx = Object.fromEntries(d.nodes.map((n) => [n.idx, n]));
  const COL = { home_only: "#00e5ff", away_only: "#ff4dd2", shared: "#7c93a8" };
  const maxW = Math.max(...d.edges.map((e) => e.weight), 0.001);
  // A few shared links for context (thin, faint), then ALL the venue-specific
  // links on top -- those differences are the whole point of this view.
  const shown = [
    ...topEdges(d.edges.filter((e) => e.tag === "shared"), 8),
    ...d.edges.filter((e) => e.tag !== "shared"),
  ];
  shown.forEach((e) => {
    const t = e.weight / maxW;
    drawEdge(svg, byIdx[e.src_idx], byIdx[e.dst_idx], COL[e.tag],
      e.tag === "shared" ? 0.5 : 0.6 + t * 1.8,
      e.tag === "shared" ? 0.3 : 0.9);
  });
  d.nodes.forEach((n) => drawNode(svg, n, { fill: "#5b6b7d" }));

  const counts = { home_only: 0, away_only: 0, shared: 0 };
  d.edges.forEach((e) => counts[e.tag]++);
  $("insight").innerHTML = `
    <h2>${d.team_name} · ${d.formation_label}</h2>
    <p class="insight-text">How the passing structure changes between home (${d.n_home})
      and away (${d.n_away}) matches. Links present in only one venue reveal where they
      adapt their build-up.</p>
    ${statRow("Home-only links", counts.home_only)}
    ${statRow("Away-only links", counts.away_only)}
    ${statRow("Shared links", counts.shared)}`;
  setLegend("homeaway");
}

async function renderDominance(svg) {
  const d = await api(`/api/dominance?team_a=${A.team.team_id}&form_a=${A.formation}` +
    `&team_b=${B.team.team_id}&form_b=${B.formation}`);
  drawPitch(svg);
  const ZC = { a: "#29d17c", b: "#ff4d4f", contested: "#ffd23f" };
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
  drawNet(d.team_a, "#00e5ff", false);
  drawNet(d.team_b, "#ff6b6b", true);

  const own = { a: 0, b: 0, contested: 0 };
  d.zones.forEach((z) => own[z.owner]++);
  $("insight").innerHTML = `
    <h2>Dominance map</h2>
    <p class="insight-text"><b style="color:#00e5ff">${d.team_a.name}</b> (attacking →) vs
      <b style="color:#ff6b6b">${d.team_b.name}</b> (← mirrored). Green = your zones of control,
      red = theirs, yellow = contested.</p>
    ${statRow("Your zones", own.a)}
    ${statRow("Their zones", own.b)}
    ${statRow("Contested", own.contested)}`;
  setLegend("dominance");
}

async function renderCounterpress(svg) {
  const d = await api(`/api/counterpress/${A.team.team_id}`);
  drawPitch(svg);
  const ZC = { press: "#29d17c", avoid: "#ff4d4f", neutral: "#ffd23f", none: "transparent" };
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
      the ball, by zone (median ${d.median_settle}s). <b style="color:#29d17c">Green</b> = slow to
      settle → press here; <b style="color:#ff4d4f">red</b> = fast → don't bother.</p>
    ${statRow("Press zones", press)}
    ${statRow("Median settle", d.median_settle + "s")}
    <p class="insight-text" style="margin-top:12px;font-size:12px;color:var(--muted)">
      Attacking direction → (left to right).</p>`;
  setLegend("counterpress");
}

// ---- insight helpers ----
function statRow(k, v) { return `<div class="stat-row"><span>${k}</span><span>${v}</span></div>`; }
function pct(v) { return Math.round(v * 100) + "%"; }

function setLegend(tab) {
  const L = $("legend");
  if (tab === "network") {
    L.innerHTML = `<h3>Strongest pass links</h3>
      <div class="gradient-bar"></div>
      <div class="gradient-labels"><span>less</span><span>more</span></div>
      <div class="row" style="margin-top:10px"><span class="dot crit"></span> critical position</div>
      <div class="row"><span class="swatch" style="background:#1e88e5"></span> node size = involvement</div>
      <div class="row" style="margin-top:6px;font-size:11px">Only the top links are drawn to keep it readable.</div>`;
  } else if (tab === "homeaway") {
    L.innerHTML = `<h3>Edges</h3>
      <div class="row"><span class="swatch" style="background:#00e5ff"></span> home only</div>
      <div class="row"><span class="swatch" style="background:#ff4dd2"></span> away only</div>
      <div class="row"><span class="swatch" style="background:#7c93a8"></span> both</div>`;
  } else if (tab === "dominance") {
    L.innerHTML = `<h3>Zones</h3>
      <div class="row"><span class="swatch" style="background:#29d17c"></span> your control</div>
      <div class="row"><span class="swatch" style="background:#ff4d4f"></span> their control</div>
      <div class="row"><span class="swatch" style="background:#ffd23f"></span> contested</div>
      <h3 style="margin-top:10px">Networks</h3>
      <div class="row"><span class="swatch" style="background:#00e5ff"></span> you</div>
      <div class="row"><span class="swatch" style="background:#ff6b6b"></span> opponent</div>`;
  } else {
    L.innerHTML = `<h3>Press map</h3>
      <div class="row"><span class="swatch" style="background:#29d17c"></span> press here (slow)</div>
      <div class="row"><span class="swatch" style="background:#ffd23f"></span> neutral</div>
      <div class="row"><span class="swatch" style="background:#ff4d4f"></span> avoid (fast)</div>`;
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
  s.appendChild(sv("rect", { x: 0, y: 0, width: 120, height: 80, rx: 3, fill: "#123a22" }));
  s.appendChild(sv("line", { x1: 60, y1: 0, x2: 60, y2: 80, stroke: "rgba(255,255,255,0.3)", "stroke-width": 0.6 }));
  positionIds.forEach((pid) => {
    const c = POS_COORDS[pid] || [60, 40];
    s.appendChild(sv("circle", { cx: c[0], cy: c[1], r: 4.5, fill: "#00e5ff" }));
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
  btn.appendChild(miniPitch(fObj.position_ids, 42, 28));
  const name = document.createElement("span"); name.className = "fname"; name.textContent = fObj.label;
  const meta = document.createElement("span"); meta.className = "fmeta"; meta.textContent = `${fObj.n_matches} games`;
  btn.appendChild(name); btn.appendChild(meta);

  pop.innerHTML = "";
  st.team.formations.forEach((f) => {
    const tile = document.createElement("div");
    tile.className = "formation-tile" + (f.code === st.formation ? " selected" : "");
    tile.appendChild(miniPitch(f.position_ids, 110, 64));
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

  document.querySelectorAll(".tab").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      TAB = b.dataset.tab;
      $("opponentControls").classList.toggle("hidden", TAB !== "dominance");
      $("teamLabelA").textContent = TAB === "dominance" ? "Your team" : "Team";
      render();
    });
  });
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
  render();
}

init();
