// ─── POSITION MAPPING ────────────────────────────────────────────────────────
// StatsBomb position names → short codes
const POS_SHORT = {
  'Goalkeeper': 'GK',
  'Right Back': 'RB', 'Left Back': 'LB',
  'Right Center Back': 'CB', 'Left Center Back': 'CB', 'Center Back': 'CB',
  'Right Wing Back': 'WB', 'Left Wing Back': 'WB',
  'Right Defensive Midfield': 'CDM', 'Left Defensive Midfield': 'CDM', 'Center Defensive Midfield': 'CDM',
  'Right Center Midfield': 'CM', 'Left Center Midfield': 'CM', 'Center Midfield': 'CM',
  'Right Attacking Midfield': 'CAM', 'Left Attacking Midfield': 'CAM', 'Center Attacking Midfield': 'CAM',
  'Right Wing': 'RW', 'Left Wing': 'LW',
  'Right Forward': 'FW', 'Left Forward': 'FW',
  'Center Forward': 'ST', 'Secondary Striker': 'ST',
};

// ─── STATE ───────────────────────────────────────────────────────────────────
let currentTeam = null;     // team name string or null
let currentVenue = 'home';
let animProgress = 0;
let animFrame = null;
let hoveredNode = null;
let hoveredEdge = null;
let processedData = null;
// 'all' | 'strong' | 'medium' | 'weak'
let activeFilter = 'all';

// ─── CANVAS SETUP ─────────────────────────────────────────────────────────────
const canvas = document.getElementById('pitchCanvas');
const ctx = canvas.getContext('2d');
const tooltip = document.getElementById('tooltip');

function resizeCanvas() {
  const wrap = canvas.parentElement;
  canvas.width = wrap.clientWidth;
  canvas.height = wrap.clientHeight;
  draw();
}

// ─── POPULATE TEAM DROPDOWN ───────────────────────────────────────────────────
function populateTeamDropdown() {
  const select = document.getElementById('teamSelect');
  const teams = Object.keys(EURO2024_DATA).sort();

  // Flag emoji map for Euro 2024 teams
  const FLAGS = {
    'Albania': '🇦🇱', 'Austria': '🇦🇹', 'Belgium': '🇧🇪', 'Croatia': '🇭🇷',
    'Czech Republic': '🇨🇿', 'Denmark': '🇩🇰', 'England': '🏴󠁧󠁢󠁥󠁮󠁧󠁿',
    'France': '🇫🇷', 'Georgia': '🇬🇪', 'Germany': '🇩🇪', 'Hungary': '🇭🇺',
    'Italy': '🇮🇹', 'Netherlands': '🇳🇱', 'Poland': '🇵🇱',
    'Portugal': '🇵🇹', 'Romania': '🇷🇴', 'Scotland': '🏴󠁧󠁢󠁳󠁣󠁴󠁿',
    'Serbia': '🇷🇸', 'Slovakia': '🇸🇰', 'Slovenia': '🇸🇮',
    'Spain': '🇪🇸', 'Switzerland': '🇨🇭', 'Turkey': '🇹🇷', 'Ukraine': '🇺🇦',
  };

  teams.forEach(team => {
    const opt = document.createElement('option');
    opt.value = team;
    const flag = FLAGS[team] || '';
    opt.textContent = `${flag} ${team}`;
    select.appendChild(opt);
  });
}

// ─── DATA PROCESSING ──────────────────────────────────────────────────────────
function processTeamData(teamName, venue) {
  if (!teamName || !EURO2024_DATA[teamName]) return null;

  const raw = EURO2024_DATA[teamName];
  const players = raw.players;

  // Apply venue modifier (simulate away conservatism)
  const venueMultiplier = venue === 'away' ? 0.85 : 1.0;
  const rawEdges = raw.edges.map((e, i) => {
    const variation = venue === 'away' ? (((i * 7919) % 100) / 100 - 0.5) * 0.1 : 0;
    return { from: e.from, to: e.to, weight: Math.round(e.weight * (venueMultiplier + variation)) };
  });

  // Build player index
  const playerIndex = {};
  players.forEach((p, i) => playerIndex[p.name] = i);

  // Compute node stats from edge data
  const totalOut = new Array(players.length).fill(0);
  const totalIn = new Array(players.length).fill(0);
  const degree = new Array(players.length).fill(0);

  rawEdges.forEach(({ from, to, weight: w }) => {
    const fi = playerIndex[from];
    const ti = playerIndex[to];
    if (fi !== undefined && ti !== undefined) {
      totalOut[fi] += w;
      totalIn[ti] += w;
      degree[fi]++;
      degree[ti]++;
    }
  });

  const totalPasses = rawEdges.reduce((s, e) => s + e.weight, 0);

  // PageRank-style importance
  const importance = players.map((_, i) => totalIn[i] / (totalPasses || 1));
  const impSorted = [...importance].sort((a, b) => b - a);
  const keyThreshold = impSorted[Math.min(1, impSorted.length - 1)];
  const isKeyPlayer = importance.map(s => s >= keyThreshold);

  // Edge strength classification
  // Thresholds: top 15% = strong, bottom 20% = weak, rest = medium
  const weights = rawEdges.map(e => e.weight);
  const sortedW = [...weights].sort((a, b) => a - b);
  const p20 = sortedW[Math.floor(sortedW.length * 0.20)] || 0;
  const p85 = sortedW[Math.floor(sortedW.length * 0.85)] || 0;
  const maxW = sortedW[sortedW.length - 1] || 1;

  const classifiedEdges = rawEdges.map(e => {
    const w = e.weight;
    let cls, label;
    if (w >= p85) { cls = 'strong'; label = 'STRONG LINK'; }
    else if (w <= p20) { cls = 'weak'; label = 'WEAK LINK'; }
    else { cls = 'medium'; label = 'MEDIUM LINK'; }
    return { from: e.from, to: e.to, weight: w, maxW, cls, label };
  });

  // Formation detection from average positions
  const defs = players.filter(p => p.x < 40 && p.pos !== 'GK').length;
  const mids = players.filter(p => p.x >= 40 && p.x <= 80).length;
  const fwds = players.filter(p => p.x > 80).length;
  const formation = `${defs}-${mids}-${fwds}`;

  // Stats
  const maxDegreeIdx = degree.indexOf(Math.max(...degree));
  const mostConnected = players[maxDegreeIdx];
  const maxEdge = classifiedEdges.reduce((a, b) => a.weight > b.weight ? a : b, classifiedEdges[0]);
  const minEdge = classifiedEdges.reduce((a, b) => a.weight < b.weight ? a : b, classifiedEdges[0]);
  const possibleEdges = players.length * (players.length - 1);
  const density = possibleEdges > 0 ? (rawEdges.length / possibleEdges).toFixed(3) : '0';
  const keyPlayers = players.filter((_, i) => isKeyPlayer[i]).slice(0, 2);

  return {
    teamName: raw.name,
    matchCount: raw.matches,
    players, edges: classifiedEdges, playerIndex,
    totalOut, totalIn, degree, importance, isKeyPlayer,
    formation, totalPasses, mostConnected, maxEdge, minEdge,
    density, keyPlayers
  };
}

// ─── COORDINATE MAPPING ───────────────────────────────────────────────────────
function pitchToCanvas(px, py, cw, ch) {
  const padding = { left: 30, right: 30, top: 20, bottom: 20 };
  const pitchW = cw - padding.left - padding.right;
  const pitchH = ch - padding.top - padding.bottom;
  return {
    x: padding.left + (px / 120) * pitchW,
    y: padding.top + (py / 80) * pitchH
  };
}

// ─── PITCH DRAWING ────────────────────────────────────────────────────────────
function drawPitch(cw, ch) {
  const PAD = { left: 30, right: 30, top: 20, bottom: 20 };
  const pw = cw - PAD.left - PAD.right;
  const ph = ch - PAD.top - PAD.bottom;
  const px = PAD.left;
  const py = PAD.top;

  // Pitch gradient background
  const pitchGrad = ctx.createLinearGradient(px, py, px, py + ph);
  pitchGrad.addColorStop(0, '#1e4a1a');
  pitchGrad.addColorStop(0.5, '#2d5a27');
  pitchGrad.addColorStop(1, '#1e4a1a');
  ctx.fillStyle = pitchGrad;
  ctx.fillRect(px, py, pw, ph);

  // Alternating stripes
  ctx.globalAlpha = 0.07;
  const stripeCount = 10;
  const stripeW = pw / stripeCount;
  for (let i = 0; i < stripeCount; i++) {
    if (i % 2 === 0) {
      ctx.fillStyle = '#fff';
      ctx.fillRect(px + i * stripeW, py, stripeW, ph);
    }
  }
  ctx.globalAlpha = 1;

  ctx.strokeStyle = 'rgba(255,255,255,0.75)';
  ctx.lineWidth = 1.5;

  // Outer boundary
  ctx.strokeRect(px, py, pw, ph);

  // Halfway line
  ctx.beginPath();
  ctx.moveTo(px + pw / 2, py);
  ctx.lineTo(px + pw / 2, py + ph);
  ctx.stroke();

  // Center circle
  const cr = (pw / 120) * 9.15;
  ctx.beginPath();
  ctx.arc(px + pw / 2, py + ph / 2, cr, 0, Math.PI * 2);
  ctx.stroke();

  // Center spot
  ctx.fillStyle = 'rgba(255,255,255,0.8)';
  ctx.beginPath();
  ctx.arc(px + pw / 2, py + ph / 2, 2, 0, Math.PI * 2);
  ctx.fill();

  const sx = pw / 120;
  const sy = ph / 80;

  // LEFT penalty box
  ctx.strokeRect(px, py + (18 * sy), 16.5 * sx, (80 - 36) * sy);
  ctx.strokeRect(px, py + (30 * sy), 5.5 * sx, 20 * sy);
  ctx.fillStyle = 'rgba(255,255,255,0.8)';
  ctx.beginPath();
  ctx.arc(px + 11 * sx, py + 40 * sy, 2, 0, Math.PI * 2);
  ctx.fill();
  ctx.save();
  ctx.beginPath();
  ctx.arc(px + 11 * sx, py + 40 * sy, 9.15 * sx, -0.93, 0.93);
  ctx.stroke();
  ctx.restore();

  // RIGHT penalty box
  ctx.strokeRect(px + (120 - 16.5) * sx, py + 18 * sy, 16.5 * sx, (80 - 36) * sy);
  ctx.strokeRect(px + (120 - 5.5) * sx, py + 30 * sy, 5.5 * sx, 20 * sy);
  ctx.fillStyle = 'rgba(255,255,255,0.8)';
  ctx.beginPath();
  ctx.arc(px + (120 - 11) * sx, py + 40 * sy, 2, 0, Math.PI * 2);
  ctx.fill();
  ctx.save();
  ctx.beginPath();
  ctx.arc(px + (120 - 11) * sx, py + 40 * sy, 9.15 * sx, Math.PI - 0.93, Math.PI + 0.93);
  ctx.stroke();
  ctx.restore();

  // Goals
  ctx.lineWidth = 2;
  ctx.strokeStyle = 'rgba(255,255,255,0.6)';
  ctx.strokeRect(px - 4, py + 34 * sy, 4, 12 * sy);
  ctx.strokeRect(px + pw, py + 34 * sy, 4, 12 * sy);

  ctx.lineWidth = 1.5;
  ctx.strokeStyle = 'rgba(255,255,255,0.75)';
}

// ─── ARROW HELPER ─────────────────────────────────────────────────────────────
function drawArrow(x1, y1, x2, y2, nodeRadius) {
  const angle = Math.atan2(y2 - y1, x2 - x1);
  const dist = Math.hypot(x2 - x1, y2 - y1);
  if (dist < nodeRadius * 2.5) return;

  const tx = x2 - Math.cos(angle) * (nodeRadius + 4);
  const ty = y2 - Math.sin(angle) * (nodeRadius + 4);

  const as = 7;
  ctx.beginPath();
  ctx.moveTo(tx, ty);
  ctx.lineTo(tx - as * Math.cos(angle - 0.4), ty - as * Math.sin(angle - 0.4));
  ctx.lineTo(tx - as * Math.cos(angle + 0.4), ty - as * Math.sin(angle + 0.4));
  ctx.closePath();
  ctx.fill();
}

// ─── POSITION COLOR ─────────────────────────────────────────────────────────
function posColor(pos) {
  if (pos === 'GK') return '#ffd43b';
  if (['CB', 'RB', 'LB', 'WB'].includes(pos)) return '#4dabf7';
  if (['CM', 'CDM', 'CAM', 'DM'].includes(pos)) return '#00ff87';
  return '#ff4d6d';
}

// ─── MAIN DRAW ────────────────────────────────────────────────────────────────
function draw() {
  const cw = canvas.width;
  const ch = canvas.height;
  ctx.clearRect(0, 0, cw, ch);

  // Background
  ctx.fillStyle = '#0a1628';
  ctx.fillRect(0, 0, cw, ch);

  if (!processedData) {
    // Show pitch but no network
    drawPitch(cw, ch);
    return;
  }

  const d = processedData;
  const t = animProgress;

  drawPitch(cw, ch);

  // Precompute node positions
  const npos = d.players.map(p => pitchToCanvas(p.x, p.y, cw, ch));

  // Node radii from passesOut stored per player
  const maxOut = Math.max(...d.totalOut, 1);
  const nodeR = d.players.map((_, i) => {
    const base = 9;
    const scale = d.totalOut[i] / maxOut;
    return base + scale * 13;
  });

  const maxW = Math.max(...d.edges.map(e => e.weight), 1);

  // ── EDGES ──
  d.edges.forEach((edge, ei) => {
    const fi = d.playerIndex[edge.from];
    const ti = d.playerIndex[edge.to];
    if (fi === undefined || ti === undefined) return;

    // Apply filter: skip if this edge class is not active
    if (activeFilter !== 'all' && edge.cls !== activeFilter) return;

    const p1 = npos[fi];
    const p2 = npos[ti];
    const isHov = hoveredEdge === ei;
    const wRatio = edge.weight / maxW;
    const lineW = 1 + wRatio * 5;

    const edgeT = Math.min(1, t * 1.5);
    const ex = p1.x + (p2.x - p1.x) * edgeT;
    const ey = p1.y + (p2.y - p1.y) * edgeT;

    ctx.save();

    if (edge.cls === 'strong') {
      ctx.globalAlpha = (isHov ? 1.0 : 0.75) * edgeT;
      ctx.shadowColor = '#00ff87';
      ctx.shadowBlur = isHov ? 20 : 10;
      ctx.strokeStyle = '#00ff87';
      ctx.lineWidth = lineW + (isHov ? 2 : 0);
      ctx.setLineDash([]);
    } else if (edge.cls === 'medium') {
      ctx.globalAlpha = (isHov ? 1.0 : 0.5) * edgeT;
      ctx.shadowBlur = 0;
      ctx.strokeStyle = isHov ? '#fff' : 'rgba(255,255,255,0.65)';
      ctx.lineWidth = lineW;
      ctx.setLineDash([]);
    } else {
      // weak — solid line, clearly visible orange-red
      ctx.globalAlpha = (isHov ? 1.0 : 0.72) * edgeT;
      ctx.shadowColor = '#ff6b35';
      ctx.shadowBlur = isHov ? 10 : 4;
      ctx.strokeStyle = '#ff6b35';
      ctx.lineWidth = Math.max(1.6, lineW);
      ctx.setLineDash([5, 5]);
    }

    ctx.beginPath();
    ctx.moveTo(p1.x, p1.y);
    ctx.lineTo(ex, ey);
    ctx.stroke();

    if (edgeT >= 0.95) {
      ctx.fillStyle = ctx.strokeStyle;
      ctx.setLineDash([]);
      drawArrow(p1.x, p1.y, p2.x, p2.y, nodeR[ti] || 10);
    }
    ctx.restore();
  });

  // ── NODES ──
  const nodeT = Math.min(1, (t - 0.3) / 0.7);

  d.players.forEach((player, i) => {
    const pos = npos[i];
    const r = nodeR[i];
    const color = posColor(player.pos);
    const isKey = d.isKeyPlayer[i];
    const isHov = hoveredNode === i;
    const alpha = Math.max(0, nodeT);

    ctx.save();
    ctx.globalAlpha = alpha;

    // KEY PLAYER glow ring
    if (isKey) {
      ctx.shadowColor = '#ff4d6d';
      ctx.shadowBlur = 20;
      for (let ri = 0; ri < 2; ri++) {
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, r + 6 + ri * 4, 0, Math.PI * 2);
        ctx.strokeStyle = ri === 0 ? 'rgba(255,77,109,0.8)' : 'rgba(255,77,109,0.3)';
        ctx.lineWidth = ri === 0 ? 2.5 : 1.5;
        ctx.stroke();
      }
      ctx.shadowBlur = 0;
    }

    if (isHov) {
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, r + 5, 0, Math.PI * 2);
      ctx.strokeStyle = 'rgba(255,255,255,0.5)';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }

    ctx.shadowColor = color;
    ctx.shadowBlur = isHov ? 20 : 10;

    const grad = ctx.createRadialGradient(pos.x - r * 0.3, pos.y - r * 0.3, 0, pos.x, pos.y, r);
    grad.addColorStop(0, lighten(color, 40));
    grad.addColorStop(1, color);
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(pos.x, pos.y, r, 0, Math.PI * 2);
    ctx.fill();

    ctx.shadowBlur = 0;
    ctx.strokeStyle = 'rgba(255,255,255,0.3)';
    ctx.lineWidth = 1;
    ctx.stroke();

    // Player name label
    ctx.fillStyle = '#fff';
    ctx.font = `500 ${10 + (isHov ? 1 : 0)}px 'Barlow Condensed'`;
    ctx.textAlign = 'center';
    ctx.shadowColor = 'rgba(0,0,0,0.8)';
    ctx.shadowBlur = 4;

    // Use last name (or last token)
    const nameParts = player.name.split(' ');
    const shortName = nameParts.length > 1 ? nameParts[nameParts.length - 1] : player.name;
    ctx.fillText(shortName, pos.x, pos.y + r + 13);

    if (isKey) {
      ctx.font = `600 9px 'Rajdhani'`;
      ctx.fillStyle = '#ff4d6d';
      ctx.fillText('KEY', pos.x, pos.y + r + 24);
    }

    ctx.restore();
  });
}

function lighten(hex, amount) {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return `rgb(${Math.min(255, r + amount)},${Math.min(255, g + amount)},${Math.min(255, b + amount)})`;
}

// ─── ANIMATION ────────────────────────────────────────────────────────────────
function startAnim() {
  if (animFrame) cancelAnimationFrame(animFrame);
  animProgress = 0;
  const duration = 900;
  const start = performance.now();

  function tick(now) {
    const raw = Math.min(1, (now - start) / duration);
    animProgress = 1 - Math.pow(1 - raw, 3); // ease out cubic
    draw();
    if (raw < 1) animFrame = requestAnimationFrame(tick);
    else animProgress = 1;
  }
  animFrame = requestAnimationFrame(tick);
}

// ─── HOVER DETECTION ─────────────────────────────────────────────────────────
canvas.addEventListener('mousemove', (e) => {
  const rect = canvas.getBoundingClientRect();
  const mx = (e.clientX - rect.left) * (canvas.width / rect.width);
  const my = (e.clientY - rect.top) * (canvas.height / rect.height);
  const cw = canvas.width, ch = canvas.height;

  if (!processedData) return;
  const d = processedData;
  const npos = d.players.map(p => pitchToCanvas(p.x, p.y, cw, ch));
  const maxOut = Math.max(...d.totalOut, 1);
  const nodeR = d.players.map((_, i) => 9 + (d.totalOut[i] / maxOut) * 13);

  let foundNode = null;
  for (let i = 0; i < d.players.length; i++) {
    if (Math.hypot(mx - npos[i].x, my - npos[i].y) < nodeR[i] + 6) {
      foundNode = i; break;
    }
  }

  let foundEdge = null;
  if (foundNode === null) {
    for (let ei = 0; ei < d.edges.length; ei++) {
      const edge = d.edges[ei];
      const fi = d.playerIndex[edge.from];
      const ti = d.playerIndex[edge.to];
      if (fi === undefined || ti === undefined) continue;
      const p1 = npos[fi], p2 = npos[ti];
      if (pointToSegmentDist(mx, my, p1.x, p1.y, p2.x, p2.y) < 6) {
        foundEdge = ei; break;
      }
    }
  }

  const changed = foundNode !== hoveredNode || foundEdge !== hoveredEdge;
  hoveredNode = foundNode;
  hoveredEdge = foundEdge;
  if (changed) draw();

  if (foundNode !== null) {
    const p = d.players[foundNode];
    const imp = (d.importance[foundNode] * 100).toFixed(1);
    const isKey = d.isKeyPlayer[foundNode];
    showTooltip(e.clientX, e.clientY, `
      <div class="tt-title">${p.name}</div>
      <div class="tt-row"><span>Position</span><span>${p.pos}</span></div>
      <div class="tt-row"><span>Passes made</span><span>${d.totalOut[foundNode]}</span></div>
      <div class="tt-row"><span>Passes received</span><span>${d.totalIn[foundNode]}</span></div>
      <div class="tt-row"><span>Importance</span><span>${imp}%</span></div>
      ${isKey ? '<div class="tt-tag neutralize">⚠ NEUTRALIZE THIS PLAYER</div>' : ''}
    `);
  } else if (foundEdge !== null) {
    const edge = d.edges[foundEdge];
    const fromShort = edge.from.split(' ').pop();
    const toShort = edge.to.split(' ').pop();
    showTooltip(e.clientX, e.clientY, `
      <div class="tt-title">${fromShort} → ${toShort}</div>
      <div class="tt-row"><span>Passes</span><span>${edge.weight}</span></div>
      <div class="tt-tag ${edge.cls}">${edge.label}</div>
    `);
  } else {
    hideTooltip();
  }
});

canvas.addEventListener('mouseleave', () => {
  hoveredNode = null;
  hoveredEdge = null;
  hideTooltip();
  draw();
});

function pointToSegmentDist(px, py, x1, y1, x2, y2) {
  const dx = x2 - x1, dy = y2 - y1;
  const lenSq = dx * dx + dy * dy;
  if (lenSq === 0) return Math.hypot(px - x1, py - y1);
  const t = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / lenSq));
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}

function showTooltip(x, y, html) {
  tooltip.innerHTML = html;
  tooltip.style.display = 'block';
  const tw = tooltip.offsetWidth;
  const th = tooltip.offsetHeight;
  tooltip.style.left = (Math.min(x + 14, window.innerWidth - tw - 10)) + 'px';
  tooltip.style.top = (Math.min(y - 10, window.innerHeight - th - 10)) + 'px';
}
function hideTooltip() {
  tooltip.style.display = 'none';
}

// ─── SIDEBAR ──────────────────────────────────────────────────────────────────
function updateSidebar(d) {
  if (!d) {
    document.getElementById('sidebar').innerHTML = `
      <div class="sidebar-placeholder">
        <div class="ph-icon">📊</div>
        <div class="ph-text">Select a team to<br>see statistics</div>
      </div>`;
    return;
  }

  const venueNote = currentVenue === 'away'
    ? `<div class="venue-indicator"><span class="icon">✈</span>Away mode: weights reduced ~15%</div>`
    : '';

  const gks = d.players.filter(p => p.pos === 'GK');
  const defs = d.players.filter(p => ['CB', 'RB', 'LB', 'WB'].includes(p.pos));
  const mids = d.players.filter(p => ['CM', 'CDM', 'CAM', 'DM'].includes(p.pos));
  const fwds = d.players.filter(p => ['ST', 'CF', 'LW', 'RW', 'FW'].includes(p.pos));

  function renderChips(arr) {
    return arr.map(p => {
      const cls = p.pos === 'GK' ? 'dot-gk'
        : ['CB', 'RB', 'LB', 'WB'].includes(p.pos) ? 'dot-def'
        : ['CM', 'CDM', 'CAM', 'DM'].includes(p.pos) ? 'dot-mid' : 'dot-fwd';
      const nameParts = p.name.split(' ');
      const shortName = nameParts.length > 1 ? nameParts[nameParts.length - 1] : p.name;
      return `<div class="player-chip"><div class="chip-dot ${cls}"></div>${shortName}</div>`;
    }).join('');
  }

  const densityPct = (parseFloat(d.density) * 100).toFixed(1);

  document.getElementById('sidebar').innerHTML = `
    ${venueNote}

    <div class="panel-section">
      <div class="section-title">Network Stats</div>
      <div class="stat-row"><span class="stat-label">Total passes</span><span class="stat-value highlight">${d.totalPasses.toLocaleString()}</span></div>
      <div class="stat-row"><span class="stat-label">Matches analysed</span><span class="stat-value">${d.matchCount}</span></div>
      <div class="stat-row"><span class="stat-label">Connections</span><span class="stat-value">${d.edges.length}</span></div>
      <div class="stat-row"><span class="stat-label">Most connected</span><span class="stat-value">${d.mostConnected ? d.mostConnected.name.split(' ').pop() : '—'}</span></div>
      <div class="stat-row"><span class="stat-label">Strongest link</span><span class="stat-value highlight">${d.maxEdge ? d.maxEdge.from.split(' ').pop() + ' → ' + d.maxEdge.to.split(' ').pop() : '—'}</span></div>
      <div class="stat-row"><span class="stat-label">Pass count</span><span class="stat-value highlight">${d.maxEdge ? d.maxEdge.weight : '—'}</span></div>
      <div class="stat-row"><span class="stat-label">Weakest link</span><span class="stat-value danger">${d.minEdge ? d.minEdge.from.split(' ').pop() + ' → ' + d.minEdge.to.split(' ').pop() : '—'}</span></div>
      <div class="density-meter">
        <div class="stat-row" style="margin-bottom:2px"><span class="stat-label">Network density</span><span class="stat-value">${densityPct}%</span></div>
        <div class="density-bar-wrap">
          <div class="density-bar" style="width:${Math.min(100, parseFloat(densityPct) * 3)}%"></div>
        </div>
      </div>
    </div>

    <div class="panel-section">
      <div class="section-title">Key Players to Neutralize</div>
      ${d.keyPlayers.map(p => {
        const i = d.players.indexOf(p);
        const pct = (d.importance[i] * 100).toFixed(1);
        const barW = Math.min(100, parseFloat(pct) * 3);
        return `<div class="key-player-card">
          <div class="kp-pos">${p.pos}</div>
          <div class="kp-name">${p.name}</div>
          <div class="kp-score">
            <div class="kp-bar-wrap"><div class="kp-bar" style="width:${barW}%"></div></div>
            <div class="kp-pct">${pct}%</div>
          </div>
        </div>`;
      }).join('')}
    </div>

    <div class="panel-section">
      <div class="section-title">Formation · ${d.formation}</div>
      <div class="row-label">Forwards</div>
      <div class="formation-row">${renderChips(fwds)}</div>
      <div class="row-label">Midfielders</div>
      <div class="formation-row">${renderChips(mids)}</div>
      <div class="row-label">Defenders</div>
      <div class="formation-row">${renderChips(defs)}</div>
      <div class="row-label">Goalkeeper</div>
      <div class="formation-row">${renderChips(gks)}</div>
    </div>

    <div class="panel-section">
      <div class="section-title">Position Legend</div>
      <div class="stat-row"><span class="stat-label" style="display:flex;align-items:center;gap:7px"><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#ffd43b"></span>Goalkeeper</span></div>
      <div class="stat-row"><span class="stat-label" style="display:flex;align-items:center;gap:7px"><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#4dabf7"></span>Defenders</span></div>
      <div class="stat-row"><span class="stat-label" style="display:flex;align-items:center;gap:7px"><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#00ff87"></span>Midfielders</span></div>
      <div class="stat-row"><span class="stat-label" style="display:flex;align-items:center;gap:7px"><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#ff4d6d"></span>Forwards</span></div>
      <div style="margin-top:10px;padding-top:10px;border-top:1px solid var(--border)">
        <div class="stat-row"><span class="stat-label">Node size</span><span class="stat-value" style="font-size:11px">∝ passes made</span></div>
        <div class="stat-row"><span class="stat-label">Edge width</span><span class="stat-value" style="font-size:11px">∝ pass volume</span></div>
        <div class="stat-row"><span class="stat-label">Data source</span><span class="stat-value" style="font-size:11px">StatsBomb</span></div>
      </div>
    </div>
  `;

  document.getElementById('formationBadge').textContent = d.formation;
  document.getElementById('statusInfo').textContent =
    `${d.teamName.toUpperCase()} · ${currentVenue.toUpperCase()} · ${d.edges.length} CONNECTIONS · ${d.matchCount} MATCHES`;
}

// ─── HEADER UPDATE ────────────────────────────────────────────────────────────
function updateHeader(d) {
  if (!d) {
    document.getElementById('headerTeamName').textContent = 'Select a Team';
    document.getElementById('headerMatchCount').textContent = '—';
    document.getElementById('headerMatchLabel').textContent = 'matches';
    return;
  }
  document.getElementById('headerTeamName').textContent = d.teamName;
  document.getElementById('headerMatchCount').textContent = d.matchCount;
  document.getElementById('headerMatchLabel').textContent = d.matchCount === 1 ? 'match' : 'matches';
}

// ─── EMPTY STATE ──────────────────────────────────────────────────────────────
function setEmptyState(show) {
  const el = document.getElementById('emptyState');
  if (el) el.style.display = show ? 'flex' : 'none';
}

// ─── CONTROLS ─────────────────────────────────────────────────────────────────
function onTeamSelectChange(teamName) {
  currentTeam = teamName;
  refresh();
}

function setVenue(venue, btn) {
  currentVenue = venue;
  document.querySelectorAll('.venue-toggle .toggle-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  refresh();
}

function setFilter(filter, btn) {
  if (filter === 'all') {
    activeFilter = 'all';
  } else {
    // Toggle off if already active (go back to 'all')
    activeFilter = (activeFilter === filter) ? 'all' : filter;
  }
  syncFilterButtons();
  draw();
}

function syncFilterButtons() {
  document.querySelectorAll('.filter-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.filter === activeFilter);
  });
}

function refresh() {
  processedData = currentTeam ? processTeamData(currentTeam, currentVenue) : null;
  updateHeader(processedData);
  updateSidebar(processedData);
  setEmptyState(!processedData);
  if (processedData) {
    startAnim();
  } else {
    draw();
  }
}

// ─── INIT ─────────────────────────────────────────────────────────────────────
window.addEventListener('resize', resizeCanvas);
populateTeamDropdown();
syncFilterButtons();
resizeCanvas();
refresh();