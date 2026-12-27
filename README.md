# Football Pre-Match Analysis Using GNNs

A dashboard that helps a coach or manager prepare for the next match: who the opponent's important players are, how they pass, and how many passes into the box to expect. Positions, not players, are the nodes of the passing graphs, and a graph neural network (GNN) makes the predictions.

## Data

This project uses **[StatsBomb Open Data](https://github.com/statsbomb/open-data)** (Hudl StatsBomb). Thank you to StatsBomb for making it freely available. Its terms of use apply; credit StatsBomb if you publish anything based on it.

| Used for | Data |
|---|---|
| Dashboard | La Liga 2015/16 |
| Training the GNN | Premier League, Serie A, Ligue 1 and La Liga 2015/16 (1,517 matches) |
| Extra test | Barcelona's 2016/17 league matches |

The raw data is not part of this repository.

## What's in the dashboard

| Tab | What it shows | Predicts? |
|---|---|---|
| Team Select | Pick teams and formations | - |
| Game Plan | Expected passes into the box, the zones they start from and the two positions most likely to play them | **Yes (GNN)** |
| Passing Network | A team's passing links, home and away | No |
| Scout Report | Main scorers, creators and build-up players, and how the team attacks | No |
| Dominance | Where two teams' passing overlaps | No |

## Run it

```
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn dashboard.main:app
```

Then open http://localhost:8000.

Game Plan also needs the match graphs (`processed/match_graphs.pkl`), which are too large to commit. Build them once:

```
git clone --depth 1 https://github.com/statsbomb/open-data.git
python -m preprocessing.build_match_graphs
```

After that the dashboard no longer needs `open-data/`. Rebuilding data or re-running the tests does. More detail is in [HOW_TO_RUN.txt](HOW_TO_RUN.txt), and [guide.md](guide.md) explains each tab.

## How accurate is it?

Every La Liga 2015/16 match was hidden once and predicted from the rest.

| Question | Always guessing the usual | GNN |
|---|---|---|
| Average miss on passes into the box | 3.9 | **3.2** |
| Picks the team with more | - | **76%** |
| "More than usual" zones that really were | 47% of all zones are | **66%** |
| Top 2 positions, formation guessed | 27% | **31%** |
| Top 2 positions, formation known | 37% | **42%** |

The season averages used include matches played after the hidden one. A stricter test on 2016/17 used only 2015/16: an average miss of 3.3 against 5.3, on a small sample (28 matches).

## Limits

Treat the predictions as a starting point, not as instructions. Most of the limits come from what the data covers:

- **One season.** Each team has at most 38 matches, and some formations only a handful. Numbers for rarely used formations are shaky.
- **Event data only.** It records what happens on the ball, not where the other players are, so off-ball movement, marking and pressing shape are missing.
- **Unknown before kick-off.** Injuries, suspensions, line-ups, tactical changes and form since 2015/16 are not included.
- **Old data.** The teams and players are those of 2015/16.
- **Football is partly random.** Some of the error would remain with any data.

Simply adding more matches of the same kind helped only a little in our tests (an average miss of 3.22 with an eighth of the matches, 3.20 with all of them). Richer data, such as player tracking and line-ups, or several seasons per team, is the more likely route to better accuracy, but this has not been tested.

Other algorithms (random forest, boosted trees, support vectors, nearest neighbours, a plain neural network and a transformer) did not clearly beat the GNN.
