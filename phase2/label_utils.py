import torch

# Thresholds calibrated for season-averaged stats (aggregated across all matches per formation)
# La Liga skews high-possession overall, so Possession bar is lower than a per-match threshold

# Recalibrated against the actual La Liga stat distributions (305 graphs):
#   total_passes  med 382, p75 449   | completion med 0.73, p75 0.76
#   avg_length    med 22.98, p75 24.6 | def_third_touch med 0.23, p75 0.27
# Old thresholds left Counter at 80% of train and Defensive at 3 samples (0 in test).
# These give train P=29/C=71/D=32 and a non-empty Defensive class in every split.
POSSESSION_MIN_PASSES = 430        # was 450
POSSESSION_MIN_COMPLETION = 0.75   # was 0.80 — p75 of completion is only 0.76
POSSESSION_MAX_AVG_LENGTH = 22.5   # was 22.0

COUNTER_MIN_AVG_LENGTH = 24.0      # was 23.0 — tightened so Counter stops swallowing everything
COUNTER_MAX_PASSES = 360           # was 400

DEFENSIVE_MIN_DEF_TOUCH_PCT = 0.26 # was 0.33 (~90th pct) — now near the median/p75 band
DEFENSIVE_MAX_PASSES = 400         # was 440

LABEL_POSSESSION = 0
LABEL_COUNTER = 1
LABEL_DEFENSIVE = 2

LABEL_NAMES = {
    LABEL_POSSESSION: "Possession",
    LABEL_COUNTER: "Counter",
    LABEL_DEFENSIVE: "Defensive",
}


def assign_label(match_stats: dict):
    total = match_stats["total_passes"]
    comp_pct = match_stats["completion_pct"]
    avg_len = match_stats["avg_pass_length"]
    def_pct = match_stats["defensive_third_touch_pct"]

    if (total > POSSESSION_MIN_PASSES
            and comp_pct > POSSESSION_MIN_COMPLETION
            and avg_len < POSSESSION_MAX_AVG_LENGTH):
        return LABEL_POSSESSION

    if avg_len > COUNTER_MIN_AVG_LENGTH and total < COUNTER_MAX_PASSES:
        return LABEL_COUNTER

    if def_pct > DEFENSIVE_MIN_DEF_TOUCH_PCT and total < DEFENSIVE_MAX_PASSES:
        return LABEL_DEFENSIVE

    return None  # Mixed — excluded


def compute_class_weights(labels: list) -> torch.Tensor:
    counts = [0, 0, 0]
    for l in labels:
        counts[l] += 1
    total = sum(counts)
    weights = [total / (3 * c) if c > 0 else 1.0 for c in counts]
    return torch.tensor(weights, dtype=torch.float)
