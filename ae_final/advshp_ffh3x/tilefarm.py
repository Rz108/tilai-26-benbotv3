"""tilefarm.py — tile-route optimizer + FUEL-AWARE harvesting (farmfuel).

Keeps the PROVEN 2-tile lookahead (farm/farmplus2 — deeper 3-chains misroute and
test worse). Adds a structural bomb-economy lever: resources give +2 score AND
0.5 bomb fuel, so 2 resources ≈ 1 bomb ≈ a shot at a +50 base kill. When the
agent is fuel-starved (team_bombs ≤ LOW_FUEL) it can't attack bases at all, so we
boost the effective value of RESOURCE tiles in the chain scoring — the agent then
refuels WHILE scoring, sustaining its ability to convert to base kills later
instead of stalling out bomb-starved (the floor failure mode).

It ONLY changes the target of a COLLECT_TILE goal (never a base/flee/bomb goal),
so it cannot touch base-rushing or safety. The fuel boost only fires when bombs
are low; at normal fuel it is byte-identical to farm. Returns a better tile cell,
or None to keep the planner's pick. try/except safe; inert when <2 tiles.

value(tile) = eff_reward / (dist_to_tile + 1)     (eff = reward, x RES_BOOST for
              resource tiles when fuel-starved)
score(tile) = value(tile) + GAMMA * best_neighbour_value(after arriving at tile)
"""
from channels import TOTAL_STEPS, VC_RESOURCE
from navigator import nav_field

GAMMA = 0.7
MAXT  = 8       # cap tiles considered (cost control)
LOW_FUEL  = 1   # team_bombs <= this -> we are fuel-starved
RES_BOOST = 2.5 # resource-tile value multiplier when fuel-starved


def _manh(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def better_tile(world, pos, agent_dir, danger, current_target, team_bombs=99):
    """Best chain-start tile, or None to defer to the planner's greedy pick."""
    try:
        tiles = world.available_tiles()          # [(pos, channel, reward), ...]
        if len(tiles) < 2:
            return None
        starved = team_bombs <= LOW_FUEL
        field = nav_field(world, pos, agent_dir, avoid=danger)
        cand = []
        for (tp, ch, rw) in tiles:
            if tp in danger:
                continue   # selfbomb fix 2: skip tiles inside pending blasts
            d = field.get(tp)
            if d is None:
                d = _manh(pos, tp)
            eff = float(rw)
            if starved and ch == VC_RESOURCE:
                eff *= RES_BOOST                 # refuel while scoring
            cand.append((tp, eff, d))
        # keep the nearest MAXT by distance (cost control)
        cand.sort(key=lambda c: c[2])
        cand = cand[:MAXT]
        if len(cand) < 2:
            return None

        def chain_score(tp, rw, d):
            v = rw / (d + 1.0)
            best_nb = 0.0
            for (tp2, rw2, _d2) in cand:
                if tp2 == tp:
                    continue
                nbv = rw2 / (_manh(tp, tp2) + 1.0)
                if nbv > best_nb:
                    best_nb = nbv
            return v + GAMMA * best_nb

        best = max(cand, key=lambda c: chain_score(*c))
        return best[0] if best[0] != current_target else None
    except Exception:
        return None
