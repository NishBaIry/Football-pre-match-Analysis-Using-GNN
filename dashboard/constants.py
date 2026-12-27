"""
Static reference data for the dashboard: StatsBomb position names and canonical
pitch coordinates, plus formation helpers.

Coordinate system: a 120 x 80 pitch, attacking LEFT -> RIGHT.
  x = depth toward the opponent goal (GK ~6, strikers ~104)
  y = width across the pitch (0 = the team's LEFT touchline, drawn at the top;
      80 = its RIGHT touchline, at the bottom; 40 = center), as in StatsBomb's data

Why canonical per-position coords give "different layout per formation":
a formation FIELDS a different SET of positions (a 3-5-2 uses 3 center backs +
two wing backs; a 4-3-3 uses four defenders + three forwards). Looking each
position up in a fixed map therefore reproduces that formation's shape - fixed
like FIFA, but distinct per formation - without mis-bucketing wing backs.
"""

# StatsBomb position id (1-25) -> human name
POSITION_NAMES = {
    1: "Goalkeeper",
    2: "Right Back",
    3: "Right Center Back",
    4: "Center Back",
    5: "Left Center Back",
    6: "Left Back",
    7: "Right Wing Back",
    8: "Left Wing Back",
    9: "Right Defensive Midfield",
    10: "Center Defensive Midfield",
    11: "Left Defensive Midfield",
    12: "Right Midfield",
    13: "Right Center Midfield",
    14: "Center Midfield",
    15: "Left Center Midfield",
    16: "Left Midfield",
    17: "Right Wing",
    18: "Right Attacking Midfield",
    19: "Center Attacking Midfield",
    20: "Left Attacking Midfield",
    21: "Left Wing",
    22: "Right Center Forward",
    23: "Center Forward",
    24: "Left Center Forward",
    25: "Secondary Striker",
}

# Short label for compact node captions
POSITION_ABBR = {
    1: "GK", 2: "RB", 3: "RCB", 4: "CB", 5: "LCB", 6: "LB",
    7: "RWB", 8: "LWB", 9: "RDM", 10: "CDM", 11: "LDM",
    12: "RM", 13: "RCM", 14: "CM", 15: "LCM", 16: "LM",
    17: "RW", 18: "RAM", 19: "CAM", 20: "LAM", 21: "LW",
    22: "RCF", 23: "ST", 24: "LCF", 25: "SS",
}

# Canonical (x, y) per position id on a 120 x 80 pitch, attacking left -> right.
POSITION_COORDS = {
    1:  (6, 40),     # GK
    2:  (24, 64),    # RB
    3:  (24, 50),    # RCB
    4:  (24, 40),    # CB
    5:  (24, 30),    # LCB
    6:  (24, 16),    # LB
    7:  (40, 70),    # RWB
    8:  (40, 10),    # LWB
    9:  (44, 52),    # RDM
    10: (44, 40),    # CDM
    11: (44, 28),    # LDM
    12: (62, 67),    # RM
    13: (60, 50),    # RCM
    14: (60, 40),    # CM
    15: (60, 30),    # LCM
    16: (62, 13),    # LM
    17: (88, 66),    # RW
    18: (78, 52),    # RAM
    19: (78, 40),    # CAM
    20: (78, 28),    # LAM
    21: (88, 14),    # LW
    22: (100, 50),   # RCF
    23: (104, 40),   # ST / CF
    24: (100, 30),   # LCF
    25: (92, 40),    # SS
}

PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0


def position_name(pos_id: int) -> str:
    return POSITION_NAMES.get(pos_id, f"Pos {pos_id}")


def position_abbr(pos_id: int) -> str:
    return POSITION_ABBR.get(pos_id, str(pos_id))


def format_formation(code) -> str:
    """'433' -> '4-3-3', '4231' -> '4-2-3-1'."""
    return "-".join(str(code))


def layout_for_formation(formation_code: str, position_ids: list) -> list:
    """
    Returns [(x, y), ...] aligned to position_ids (which are ordered by node
    index, i.e. the lineup order). Geometry comes from the canonical map, so the
    shape reflects the actual positions this formation fields. formation_code is
    accepted for API symmetry / future per-formation overrides.

    If two nodes would land on the exact same point (rare, duplicate role data),
    the later one is nudged sideways so both stay visible.
    """
    coords = []
    used = {}
    for pos_id in position_ids:
        x, y = POSITION_COORDS.get(pos_id, (60, 40))
        key = (x, y)
        if key in used:
            used[key] += 1
            y = min(max(y + 6 * used[key], 6), PITCH_WIDTH - 6)
        else:
            used[key] = 0
        coords.append((float(x), float(y)))
    return coords
