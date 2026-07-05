"""search.py — deployable short-horizon escape search bolted onto v33.

Runs purely from the agent's WorldModel reconstruction (no env access), so it
works in production. It is a SAFETY LAYER over v33: it only overrides v33's
chosen action when a multi-tick blast simulation proves v33's action is fatal
(no surviving continuation through the horizon) AND a valid alternative DOES
survive. Otherwise it defers to v33. By construction it can only reduce deaths.

Forward model = WorldModel.future_danger_map (a faithful port of the env blast
dynamics) + the env's turn/move mechanics. Opponent-placed future bombs are not
known, so this catches the common case: walking into an EXISTING bomb's blast
that detonates before you can escape.
"""
from collections import deque
from channels import (
    MOVE_DELTA, ACTION_FORWARD, ACTION_BACKWARD, ACTION_LEFT, ACTION_RIGHT,
    ACTION_STAY, ACTION_PLACE_BOMB, DIR_RIGHT, DIR_DOWN, DIR_LEFT, DIR_UP,
    BOMB_TIMER, BOMB_DAMAGE,
)

HP_LOW = BOMB_DAMAGE   # <= one bomb-hit from death: opponent-bomb caution justified here only

HORIZON = BOMB_TIMER + 1

# turn transitions (LEFT/RIGHT rotate facing, no move)
_TURN_L = {DIR_RIGHT: DIR_UP, DIR_UP: DIR_LEFT, DIR_LEFT: DIR_DOWN, DIR_DOWN: DIR_RIGHT}
_TURN_R = {DIR_RIGHT: DIR_DOWN, DIR_DOWN: DIR_LEFT, DIR_LEFT: DIR_UP, DIR_UP: DIR_RIGHT}
_OPP    = {DIR_RIGHT: DIR_LEFT, DIR_LEFT: DIR_RIGHT, DIR_UP: DIR_DOWN, DIR_DOWN: DIR_UP}
# wall_bits edge bit per direction (matches WorldModel border seeding: R=0,D=1,L=2,U=3)
_BIT    = {DIR_RIGHT: 0, DIR_DOWN: 1, DIR_LEFT: 2, DIR_UP: 3}
_DELTA  = {DIR_RIGHT: (1, 0), DIR_DOWN: (0, 1), DIR_LEFT: (-1, 0), DIR_UP: (0, -1)}


def _move_blocked(wm, x, y, mdir):
    gs = wm.grid_size
    nx, ny = x + _DELTA[mdir][0], y + _DELTA[mdir][1]
    if not (0 <= nx < gs and 0 <= ny < gs):
        return True
    if bool(wm.wall_bits[x, y] & (1 << _BIT[mdir])):      # indestructible/border edge
        return True
    if frozenset({(x, y), (nx, ny)}) in wm.dest_edges:    # destructible edge (still standing)
        return True
    return False


def _step(wm, pos, facing, action):
    """Apply one action → (next_pos, next_facing). Bumping a wall = stay."""
    x, y = pos
    if action == ACTION_LEFT:
        return pos, _TURN_L[facing]
    if action == ACTION_RIGHT:
        return pos, _TURN_R[facing]
    if action in (ACTION_STAY, ACTION_PLACE_BOMB):
        return pos, facing
    mdir = facing if action == ACTION_FORWARD else _OPP[facing]
    if _move_blocked(wm, x, y, mdir):
        return pos, facing
    return (x + _DELTA[mdir][0], y + _DELTA[mdir][1]), facing


def _survivable(wm, pos, facing, first_action, horizon=HORIZON, anticipate=False):
    """Does a continuation after `first_action` avoid every blast through horizon?
    If anticipate (used only at LOW HP), also treat each enemy within Chebyshev dist 2
    as if it bombs now — avoid being trapped by a nearby enemy's imminent bomb when one
    hit would kill us."""
    dmap = dict(wm.future_danger_map(horizon=horizon))
    if first_action == ACTION_PLACE_BOMB:                 # fold in our own new bomb
        for c in wm.get_blast_cells(int(pos[0]), int(pos[1])):
            t = BOMB_TIMER
            if c not in dmap or t < dmap[c]:
                dmap[c] = t
    if anticipate:
        try:
            px, py = int(pos[0]), int(pos[1])
            for e in wm.enemies.values():
                ex, ey = int(e.pos[0]), int(e.pos[1])
                if max(abs(ex - px), abs(ey - py)) <= 2:
                    for c in wm.get_blast_cells(ex, ey):
                        if c not in dmap or BOMB_TIMER < dmap[c]:
                            dmap[c] = BOMB_TIMER
        except Exception:
            pass

    def dead(cell, t):
        return dmap.get(cell) == t

    p1, f1 = _step(wm, pos, facing, first_action)
    if dead(p1, 1):
        return False
    seen = {(p1, f1, 1)}
    q = deque([(p1, f1, 1)])
    moves = (ACTION_FORWARD, ACTION_BACKWARD, ACTION_LEFT, ACTION_RIGHT, ACTION_STAY)
    while q:
        cp, cf, t = q.popleft()
        if t >= horizon:
            return True
        for a in moves:
            np_, nf = _step(wm, cp, cf, a)
            nt = t + 1
            if dead(np_, nt):
                continue
            st = (np_, nf, nt)
            if st not in seen:
                seen.add(st)
                q.append(st)
    return False


def override(wm, base_action, pos, facing, mask, horizon=HORIZON, hp=None):
    """Defer to v33 unless its action is fatal, then productive-escape. HP-AWARE: when
    our HP is low (<= one bomb-hit) turn ON opponent-bomb anticipation."""
    try:
        pos = (int(pos[0]), int(pos[1]))
        facing = int(facing)
        anticipate = (hp is not None and hp <= HP_LOW)
        if _survivable(wm, pos, facing, base_action, horizon, anticipate):
            return base_action
        # base action is fatal. PRODUCTIVE ESCAPE: survivable action CLOSEST to v33's goal.
        target = _step(wm, pos, facing, base_action)[0]
        survivable_acts = [a for a in (ACTION_FORWARD, ACTION_BACKWARD, ACTION_LEFT,
                                       ACTION_RIGHT, ACTION_STAY)
                           if a < len(mask) and mask[a]
                           and _survivable(wm, pos, facing, a, horizon, anticipate)]
        if not survivable_acts:
            return base_action       # nothing survives — defer to v33
        # advshp: ADVERSARIAL escape tie-break. Among already-survivable escapes,
        # prefer those that ALSO survive when nearby enemies are assumed to bomb
        # now (anticipate=True). Pure tie-break — falls back to survivable_acts if
        # none are adv-safe, so it never forfeits a survivable escape and never
        # overrides more often than v33's search already does (no added timidity).
        adv_acts = [a for a in survivable_acts
                    if _survivable(wm, pos, facing, a, horizon, True)]
        pool = adv_acts if adv_acts else survivable_acts
        def _toward(a):
            c = _step(wm, pos, facing, a)[0]
            return abs(c[0] - target[0]) + abs(c[1] - target[1])
        return min(pool, key=_toward)
    except Exception:
        return base_action       # never let the search crash the agent
