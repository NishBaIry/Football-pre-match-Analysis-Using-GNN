# Feature Guide — Plain-English Explanations

Simple explanations of how the harder features actually work, and what the numbers mean.

---

## Game Plan — Pre-Match Prediction

**The question it answers:** "We play this team next. How dangerous will they be, where will it come from, and who will supply it?"

It is the only tab that **predicts**. The others describe the 2015/16 season.

### What it predicts

Everything is counted in **passes into the box**: completed passes from outside the penalty area to inside it.

| On screen | Meaning | From |
|---|---|---|
| Expected passes into the box | How many each team should manage in this match | GNN |
| Coloured zones | How many start in each zone, compared with an average La Liga side | GNN |
| Most likely to play those passes | The two positions expected to supply the most | GNN |
| Links that made the most open-play shots | **Not a prediction.** Counted from the season | Season count |

### How a prediction is made

1. Take every 2015/16 match of the attacking team, and every match of the team defending against them.
2. Average them, counting matches in the same formation and at the same venue more. The weights are **learned** from 1,517 matches in four leagues.
3. A **GNN** corrects that average. It reads both teams' passing networks: 25 positions, 12 zones and the links between them. All three predictions come from this one model.

It runs when you pick the teams, so changing a team, formation or venue gives a new prediction.

### How good is it?

Every La Liga 2015/16 match was hidden once and predicted from the rest (760 predictions):

| Question | Always naming the usual | The model |
|---|---|---|
| Average miss on passes into the box | 3.9 | **3.2** |
| Picks the team with more | – | **76%** |
| Zones called "more than usual" that really were | 47% of all zones are | **66%** |
| Top 2 positions, formation guessed | 27% | **31%** |
| Top 2 positions, formation known | 37% | **42%** |

The season averages include matches played after the hidden one. A stricter test on 28 Barcelona matches from 2016/17 used 2015/16 only: an average miss of 3.3 against 5.3, but no clear gain on the two positions unless the formation was known.

### Why a GNN?

Random forest, boosted trees, support vectors, nearest neighbours, a plain neural network and a transformer were put through the same test (`experiments/other_models.py`). None clearly beat the GNN, so it stayed.

It isn't far ahead either: the best of them finish within a fraction of a point of it, and a simple regression scored about the same. So better **information** should matter more than a better algorithm.

### One-liner

> **It predicts how many passes into the box each team will manage, where they start and who plays them, from both teams' whole season.**

---

## Scout Report — Players to Watch

**The question it answers:** "Who scores, who creates and who moves the ball forward for this team?"

It shows **facts from 2015/16**, not predictions, for the matches a team started in the chosen formation. Everything is counted for the **player** who did it, not for the position.

| On screen | What is counted |
|---|---|
| Main scorers | Goals, shots and xG, leaving out penalties. Ranked by goals + xG |
| Main creators | Passes that led straight to a shot, set pieces included |
| Build-up players | Completed open-play passes that took the ball at least a quarter closer to goal. Goalkeepers are left out, because their long kicks aren't build-up |
| How they attack | Shots, passes into the box, share of the passes and pass length per match, next to the La Liga average |

On the pitch, the circle's colour is a player's first role and each extra ring is another one.

It used to show a Possession / Counter / Defensive label from an earlier GNN. That was removed because it said "Possession" for 19 of the 20 teams in their most-used formation, so it told a coach very little.

The counting is in `dashboard/scouting.py`.

---

## Feature 3 — Dominance Comparison (Your Team vs Opponent)

**The question it answers:** "If my team attacks into a given patch of the pitch, is that the opponent's strong side or their weak side?"

### The underlying quantity: "strength"

For each zone of the pitch, each team gets a **strength** number. It's just the **sum of passing-edge weights whose midpoint lands in that zone**:

```
strength[zone] += edge weight    # for every passing link landing there
```

And each edge weight is that link's **passes per minute** (the normalized pass frequency from the graph build). So a zone's strength = **the total passing volume a team routes through that patch of pitch.** A zone busy with thick, frequent passing links piles up a high number; a quiet corner stays near zero.

### The two strengths per zone

- `a` = **Your team's** summed edge weights in that zone (un-mirrored).
- `b` = **The opponent's** summed edge weights, but **turned around** (`x → 120 - x`, `y → 80 - y`).

Why turn the opponent around? Both teams' networks are drawn attacking left→right in their own frame. Turning the opponent lines up **their attack with your defense**, and their right winger with your left back — so overlaying the two answers "where I attack, is that their strong or weak side?"

### The 1.2 — what it really compares

`1.2` is **not** a percentage of the pitch or of possession. It's a plain multiplier on a **head-to-head ratio** between the two teams' strengths in the same zone:

```
if a > 1.2 * b   →  "a"  (green — you dominate this zone)
if b > 1.2 * a   →  "b"  (red — they dominate)
else             →  "contested" (yellow)
```

So `1.2` means **"one team must have at least 20% more passing volume than the other in that zone to own it."** The `%` is purely **your strength relative to theirs** — nothing else:

- You own the zone when `a / b > 1.2` (you have >20% more volume there).
- They own it when `b / a > 1.2`.
- Anything closer than that 20% gap → **contested** (yellow).

### Why the margin exists

Without it, winning a zone by a single pass would flip it hard green or red — a coin-flip owner. The 20% dead-band is a **significance threshold**: it forces a *meaningful* gap before the tool claims a zone belongs to someone, and paints the genuinely close ones yellow.

### One-liner

> **1.2 is a ratio between the two teams' per-zone passing volumes, requiring a 20% edge to declare a winner — not a percentage of any pitch total.**
