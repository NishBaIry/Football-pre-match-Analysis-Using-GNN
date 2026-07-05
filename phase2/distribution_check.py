"""
Read-only diagnostic: does keeping the absolute La Liga label thresholds still
yield a healthy 3-class split once Premier League is added to train?

Prints per-class counts (Possession / Counter / Defensive / Mixed) for
La Liga-only vs La Liga+PL train, plus median/p75 of the four match_stats for
the PL graphs alone (compare to the La Liga bands in label_utils.py).

Run from project root:  python phase2/distribution_check.py
              or:       python -m phase2.distribution_check

Decision rule: keep the absolute thresholds IF all three classes stay
non-trivial and Mixed doesn't swallow most PL graphs. Only recalibrate if a
class collapses.
"""

import statistics

try:  # works both as `python -m phase2.distribution_check` and `python phase2/distribution_check.py`
    from phase2.data_prep import _load_season_graphs, TRAIN, LALIGA
    from phase2.label_utils import assign_label, LABEL_NAMES
except ModuleNotFoundError:
    from data_prep import _load_season_graphs, TRAIN, LALIGA
    from label_utils import assign_label, LABEL_NAMES

STAT_KEYS = [
    "total_passes",
    "completion_pct",
    "avg_pass_length",
    "defensive_third_touch_pct",
]


def _counts(graphs: list) -> dict:
    counts = {"Possession": 0, "Counter": 0, "Defensive": 0, "Mixed": 0}
    for g in graphs:
        label = assign_label(g["match_stats"])
        counts[LABEL_NAMES.get(label, "Mixed")] += 1
    return counts


def _print_counts(title: str, graphs: list):
    counts = _counts(graphs)
    total = len(graphs)
    print(f"\n{title}  (n={total})")
    for name in ("Possession", "Counter", "Defensive", "Mixed"):
        c = counts[name]
        pct = 100 * c / total if total else 0.0
        print(f"  {name:<11} {c:>4}  ({pct:4.1f}%)")


def _print_stat_bands(title: str, graphs: list):
    print(f"\n{title}  (n={len(graphs)})")
    print(f"  {'stat':<28} {'median':>8} {'p75':>8}")
    for key in STAT_KEYS:
        vals = sorted(g["match_stats"][key] for g in graphs)
        if not vals:
            continue
        med = statistics.median(vals)
        p75 = vals[min(len(vals) - 1, int(0.75 * len(vals)))]
        print(f"  {key:<28} {med:>8.2f} {p75:>8.2f}")


def main():
    all_train = []
    for comp, season in TRAIN:
        all_train.extend(_load_season_graphs(comp, season))

    laliga = [g for g in all_train if g["competition_id"] == LALIGA]
    prem = [g for g in all_train if g["competition_id"] != LALIGA]

    print("\n" + "=" * 60)
    print("LABEL DISTRIBUTION CHECK — absolute thresholds")
    print("=" * 60)
    _print_counts("La Liga only", laliga)
    _print_counts("La Liga + Premier League", all_train)

    print("\n" + "-" * 60)
    print("PL stat bands (compare to La Liga bands in label_utils.py:")
    print("  total_passes med 382/p75 449 | completion med 0.73/p75 0.76")
    print("  avg_length med 22.98/p75 24.6 | def_third_touch med 0.23/p75 0.27)")
    print("-" * 60)
    _print_stat_bands("Premier League graphs only", prem)

    print()


if __name__ == "__main__":
    main()
