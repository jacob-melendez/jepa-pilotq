"""Numbers every module shares. Changing one here changes the experiment, so read docs/interfaces.md first."""
GAME = "Boxing"
N_ACTIONS = 18
SIZE = 64            # frames are 64x64 RGB uint8
CTX = 4              # real context frames (0..3) given to every model
EMBED = 192          # latent width
T_EVAL = 500         # length of P20 and R20 sequences

SCORE = (CTX, 64)    # primary H1 window: steps 4..63 (half-open)
WINDOW = 10          # calibration and skill windows, in steps
SKILL_MIN = 0.2      # horizon = first step where windowed skill drops below this

# H2's condition 1: decoded real frames must keep this share of the high-band power, and that power must match the real picture. Without the
# second part, a decoder that draws noise passes. The correlation is taken after subtracting the static background, which alone gives 0.84.
MIN_HIGH_POWER, MIN_HIGH_CORR = 0.25, 0.3

# Object order in every `positions` array [T, object, xy]
OBJECTS = ("player", "opponent")
P1_OBJECTS = ("white_boxer", "black_boxer")   # the names Project 1's tracker uses

# Policies and splits as stored in the .h5
AGENT, RANDOM = 0, 1
POLICIES = ("agent", "random")
TRAIN, VAL = 0, 1
EPSILON = 0.05       # epsilon-greedy noise on DIAMOND's agent (same as Project 1)
HOLD_P = 0.25        # random policy: chance per step of drawing a new action (mean hold 4 steps)

# Environment seeds. tests/test_base.py asserts that these never overlap.
SEEDS = {
    "P20": range(1000, 1020),
    "R20": range(3000, 3020),
    "train": range(10000, 20000),
    "val": range(20000, 30000),
    "starts": range(30000, 40000),   # training-side short starts for the average-position baseline
}
RQ3_SEEDS = range(2000, 2005)        # used by Project 1, so off limits too
SET_POLICY = {"P20": AGENT, "R20": RANDOM}
N_DIAMOND_RUNS = 8

# RAM bytes (AtariARI) and their linear map to 64x64 pixel coordinates, fitted on Project 1's tracker on P20. player_x is about 3 px too
# far right when the player stands right of the opponent, which P20 never shows but random play does. So RAM is only a rough cross-check.
RAM = {"player_x": 32, "player_y": 34, "opponent_x": 33, "opponent_y": 35,
       "clock": 17, "player_score": 18, "opponent_score": 19}
RAM_TO_PX = {"player_x": (0.429, 3.318), "player_y": (0.299, 18.515),
             "opponent_x": (0.401, 3.294), "opponent_y": (0.306, 17.873)}
RAM_MINUTE = 16      # its high half is the minute digit of the clock

# Columns of `labels`: RAM positions in pixels, seconds left, points, then Project 1's tracker (NaN when it finds nothing).
LABELS = ("player_x", "player_y", "opponent_x", "opponent_y", "clock", "player_score", "opponent_score",
          "trk_player_x", "trk_player_y", "trk_opponent_x", "trk_opponent_y")


def label_columns(*names: str) -> list[int]:
    return [LABELS.index(n) for n in names]


TRK_COLUMNS = label_columns("trk_player_x", "trk_player_y", "trk_opponent_x", "trk_opponent_y")

# Rollout arms (folder names)
ARMS = ("real", "diamond", "diamond_ruler", "jepa_real", "jepa_latent", "jepa_pixel", "jepa_oncetrip", "jepa_noise",
        "ruler_frozen", "ruler_average")
