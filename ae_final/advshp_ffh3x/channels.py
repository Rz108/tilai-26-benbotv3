"""
channels.py — All index constants for observations, actions, and directions.

Channel indices verified against til_environment.observation.ViewChannel.
"""

# ---------------------------------------------------------------------------
# Viewcone channel indices  (7 × 5 × 25  for agent_viewcone)
# ---------------------------------------------------------------------------
VC_VISIBLE        = 0   # 1.0 if cell is in line-of-sight

# Structural (indestructible) wall edges — one channel per cardinal direction
VC_WALL_E         = 1   # RIGHT edge wall
VC_WALL_S         = 2   # DOWN  edge wall
VC_WALL_W         = 3   # LEFT  edge wall
VC_WALL_N         = 4   # UP    edge wall

# Tile types (one-hot; TILE_EMPTY = 5 means no collectible)
VC_TILE_EMPTY     = 5
VC_RECON          = 6
VC_MISSION        = 7
VC_RESOURCE       = 8

# Entity presence — split by ally / enemy
VC_ALLY_AGENT     = 9
VC_ENEMY_AGENT    = 10
VC_ALLY_BASE      = 11
VC_ENEMY_BASE     = 12

# Destructible wall edges (mirrors WALL_* but only set when breakable)
VC_DWALL_E        = 13
VC_DWALL_S        = 14
VC_DWALL_W        = 15
VC_DWALL_N        = 16

# Active bombs — split by ally / enemy
VC_ALLY_BOMB      = 17
VC_ENEMY_BOMB     = 18
VC_ALLY_BOMB_TIMER  = 19  # countdown ticks remaining (continuous float)
VC_ENEMY_BOMB_TIMER = 20

# Normalised health ratios [0, 1]
VC_ALLY_AGENT_HP  = 21
VC_ENEMY_AGENT_HP = 22
VC_ALLY_BASE_HP   = 23
VC_ENEMY_BASE_HP  = 24

TILE_CHANNELS = [VC_MISSION, VC_RESOURCE, VC_RECON]
TILE_REWARD   = {VC_MISSION: 5.0, VC_RESOURCE: 2.0, VC_RECON: 1.0}

# ---------------------------------------------------------------------------
# Wall-channel → neighbour-delta mapping (used by WorldModel edge tracking)
# ---------------------------------------------------------------------------
WALL_CHANNEL_DELTAS = {
    VC_WALL_E:  ( 1,  0),
    VC_WALL_S:  ( 0,  1),
    VC_WALL_W:  (-1,  0),
    VC_WALL_N:  ( 0, -1),
}
DWALL_CHANNEL_DELTAS = {
    VC_DWALL_E: ( 1,  0),
    VC_DWALL_S: ( 0,  1),
    VC_DWALL_W: (-1,  0),
    VC_DWALL_N: ( 0, -1),
}

# ---------------------------------------------------------------------------
# Action indices
# ---------------------------------------------------------------------------
ACTION_FORWARD    = 0
ACTION_BACKWARD   = 1
ACTION_LEFT       = 2   # turn left  (no lateral movement)
ACTION_RIGHT      = 3   # turn right (no lateral movement)
ACTION_STAY       = 4
ACTION_PLACE_BOMB = 5
NUM_ACTIONS       = 6

# ---------------------------------------------------------------------------
# Direction codes  (0=RIGHT  1=DOWN  2=LEFT  3=UP)
# ---------------------------------------------------------------------------
DIR_RIGHT = 0
DIR_DOWN  = 1
DIR_LEFT  = 2
DIR_UP    = 3

# MOVE_DELTA[direction][action] = (dx, dy)   (+x=east, +y=south)
# LEFT/RIGHT are turns; they map to a perpendicular delta so path_to_action
# will issue a turn when the agent needs to face a new direction.
MOVE_DELTA = {
    DIR_RIGHT: {
        ACTION_FORWARD:  ( 1,  0),
        ACTION_BACKWARD: (-1,  0),
        ACTION_LEFT:     ( 0, -1),
        ACTION_RIGHT:    ( 0,  1),
    },
    DIR_DOWN: {
        ACTION_FORWARD:  ( 0,  1),
        ACTION_BACKWARD: ( 0, -1),
        ACTION_LEFT:     ( 1,  0),
        ACTION_RIGHT:    (-1,  0),
    },
    DIR_LEFT: {
        ACTION_FORWARD:  (-1,  0),
        ACTION_BACKWARD: ( 1,  0),
        ACTION_LEFT:     ( 0,  1),
        ACTION_RIGHT:    ( 0, -1),
    },
    DIR_UP: {
        ACTION_FORWARD:  ( 0, -1),
        ACTION_BACKWARD: ( 0,  1),
        ACTION_LEFT:     (-1,  0),
        ACTION_RIGHT:    ( 1,  0),
    },
}

# Inverse: DELTA_TO_ACTION[direction][(dx,dy)] -> action index
DELTA_TO_ACTION = {
    d: {v: k for k, v in acts.items()}
    for d, acts in MOVE_DELTA.items()
}

# ---------------------------------------------------------------------------
# Viewcone geometry
# ---------------------------------------------------------------------------
VC_ROWS      = 7   # behind=2 + agent + ahead=4
VC_COLS      = 5   # left=2  + agent + right=2
VC_AGENT_ROW = 2   # agent sits at row 2 (0-indexed from the back)
VC_AGENT_COL = 2

# ---------------------------------------------------------------------------
# Environment constants  (must match bomberman_config.yaml)
# ---------------------------------------------------------------------------
BOMB_DAMAGE        = 20.0
BOMB_TIMER         = 5       # default_config R+5 (config timer 4 +__post_init__ 1); fuse5 bet vs swarm's 4
BLAST_RADIUS       = 2
AGENT_MAX_HP       = 60.0
BASE_MAX_HP        = 100.0
BOMB_COST          = 1.5
BASE_RESOURCE_RATE = 0.1
FREEZE_TURNS       = 3
TILE_RESPAWN_STEPS = 40
TOTAL_STEPS        = 200
GRID_SIZE          = 16
