# Feature Guide — Plain-English Explanations

Simple explanations of how the harder features actually work, and what the numbers mean.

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
- `b` = **The opponent's** summed edge weights, but **mirrored** horizontally (`x → 120 - x`).

Why mirror the opponent? Both teams' networks are drawn attacking left→right in their own frame. Flipping the opponent lines up **their attack with your defense** — so overlaying the two answers "where I attack, is that their strong or weak side?"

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

---

## Feature 4 — Counter-Press Window Detector

**The question it answers:** "After I lose the ball to the opponent, in which zones are they slowest to get organized — so where should I immediately press to win it straight back?"

### The metric: "settle time"

For each opponent possession, settle time is:

```
settle = first successful pass time − ball-won time
```

That's the gap between:
- **start** — the moment they *win the ball back* (first event of the possession), and
- **first successful pass** — their first *completed* pass in that possession.

So it is **not** "time to progress the ball up the pitch." It's **"how many seconds after regaining the ball until they play their first clean pass"** — i.e. how long they take to **settle and secure** possession. Instant safe pass = low settle time. Dwelling, dribbling, or fumbling before the first pass = high settle time.

### The press logic (and why it's counter-intuitive)

You press where they're **slow**, not where they're smooth:

```
avg ≥ median × 1.12  →  "press"    # SLOW to settle here = vulnerable
avg ≤ median × 0.88  →  "avoid"    # FAST to settle here = don't bother
else                 →  "neutral"
```

- **Press where they're SLOW** (high settle). A slow first pass means they're fumbling to get organized after the turnover — that's the window to swarm them and win it back.
- **Avoid where they're FAST** (low settle). If they play out cleanly and quickly there, pressing just gets bypassed and pulls your shape apart.

### "Slow" is relative to the team itself

The threshold uses `median × 1.12`, where `median` is **that team's own median across its zones** — not a league-wide constant. So "slow" is judged against the team's own baseline: a possession side's 4s and a counter-attacking side's 2s can each be "slow *for them*." The press map shows the weak spots **in that specific team's** recovery habit, not who's slow in absolute terms.

### One-liner

> **The metric is the time a team takes to make its first clean pass after winning the ball back, per pitch zone — and you press in the zones where that time is unusually *long for them*, because that's where their recovery is shakiest.**

---

## The GNN — What It Is and How It Learns

**The question it answers:** "Given a team's passing shape, what *style* do they play — Possession, Counter, or Defensive?" The GNN looks at the whole passing network and outputs one of those three labels.

> **A quick number correction:** the per-node feature vector is **28 numbers, not 128.** The `64` you might be thinking of is the *hidden* size inside the network (see below). So the shape is **28 → 64 → 64 → 3**.

### What a "graph" is here

Each team's formation becomes a small graph:

- **11 nodes** — one per position on the pitch (goalkeeper, right-back, defensive mid, striker, …). Not per player — **per position**, so a model trained on 2012 Barcelona still works on 2024 Leverkusen.
- **Edges** — a link between two positions, weighted by **passes per minute** between them. Thick edge = those two positions combine constantly.

### The 28 numbers on each node (the features used for training)

Every one of the 11 nodes carries a **28-dimensional feature vector** — a list of 28 numbers describing that position:

| Part | Size | What it is |
|---|---|---|
| Position one-hot | 25 | Which position this is (StatsBomb IDs 1–25). Exactly one of the 25 slots is a `1`, the rest `0` — it's how the node says "I'm the left-back." |
| Pass completion rate | 1 | Share of this position's passes that are completed. |
| Average touch zone | 1 | Where on the pitch this position touches the ball: `0` = defensive third, `0.5` = middle, `1` = attacking third. |
| Average pass length | 1 | How long this position's passes are (in meters, normalized as `length / 50`). |

**Why average pass length is in there:** the *Counter* style is literally defined by long passes. Without this feature the model kept confusing Counter with Defensive (both are low-pass-volume styles). Adding it gave the model the one clue that separates them.

The **edge weights (passes/minute) are fed into the network too** — they're not just decoration. An unweighted position graph looks nearly identical for every team; the pass volumes are what actually carry a team's tactical fingerprint.

### What "message passing" means (the 2 layers)

A GNN learns by letting each node **talk to its neighbors** and blend in what they say. One "layer" = one round of this. We do it **twice**.

Think of each node as holding a vector of numbers (its current "understanding of itself"). One layer of message passing does, for every node:

1. **Gather** — look at every neighboring node it's connected to.
2. **Weight** — scale each neighbor's contribution by the **edge weight** (passes/minute). A position you pass to constantly influences you more than one you barely connect with.
3. **Combine** — add up those weighted neighbor vectors together with the node's own vector.
4. **Transform** — push the result through a small learned formula (a matrix multiply + a `ReLU`, which just zeros out negatives), producing the node's **new** vector.

After **layer 1**, every node's vector reflects itself **plus its direct passing partners.** After **layer 2**, because its neighbors already absorbed *their* neighbors in layer 1, each node now reflects a **two-pass-wide neighborhood** — the local structure around it. Two layers is enough to capture "who feeds whom, and who feeds them" without the whole graph blurring into mush.

Between and after the layers we apply **Dropout (0.3)** — during training it randomly ignores 30% of the numbers each pass, which stops the model from over-relying on any single quirk (a regularizer that helps it generalize).

### From 11 nodes to one team label

After the two message-passing layers, we have 11 refined node vectors. To label the *whole team* we:

1. **Global mean pool** — average all 11 node vectors into a single vector for the team. (This is also why the model handles any formation: whether it's 11 nodes in a 4-3-3 or a 3-5-2, averaging always yields one team vector.)
2. **Linear classifier** — a final learned formula turns that team vector into **3 scores**, one per style. The highest score wins → Possession / Counter / Defensive.

### What is actually "updating" during training — the weights

The **weights** are the numbers inside those "learned formulas" — the matrices in the two `GraphConv` layers and the final `Linear` classifier. They start as **random numbers**, so at first the model guesses nonsense. Training fixes them, over and over:

1. **Forward pass** — run a team's graph through the network; it outputs 3 style scores.
2. **Loss** — compare the predicted style to the *true* style label. The gap is a single number called the **loss** (via weighted cross-entropy — "weighted" so the rare Defensive class isn't ignored).
3. **Backward pass (backpropagation)** — the math works out, for **each individual weight**, "if I nudge you up a little, does the loss go up or down, and by how much?" That's the gradient.
4. **Update** — the optimizer (**Adam**) nudges every weight a small step in the direction that *reduces* the loss.

Repeat across all the training graphs, many times (each full sweep = one **epoch**). Each pass, the weights drift toward values that make the network's predictions match reality. **That drifting of the weight numbers, driven by the loss gradient, is "learning."** The final frozen weights are saved to `best_model.pt`.

### Why we stop at the *best* checkpoint, not the last

We don't keep the model from the final epoch — we keep the one that scored best on the **validation set**, judged by **macro-F1** (an average that weights all 3 styles equally). On our imbalanced data, plain accuracy would reward a lazy model that always predicts the common class and never says "Defensive." Macro-F1 forces it to get the rare class right too — that's what lifted Defensive from a useless 0.00 to ~0.86.

### One-liner

> **The GNN turns a team into an 11-position passing graph, lets each position blend in its passing partners twice (message passing, scaled by passes-per-minute), averages the result into one team vector, and reads off a style — and "training" just means repeatedly nudging the network's internal weight numbers to shrink the gap between its guessed style and the true one.**
