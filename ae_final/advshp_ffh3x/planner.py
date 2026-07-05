"""
planner.py — Expected-value goal scorer.

Every possible goal is scored by:
    EV = raw_value * urgency / (bfs_steps_to_reach + 1)

The highest-EV goal is returned first.  This naturally handles trade-offs
a fixed FSM can't: a dying enemy base 1 step away always beats a mission
tile 3 steps away, and defending becomes worth it exactly when the threat
is severe enough.

GoalType catalogue
------------------
FLEE          — infinite EV if agent is in a blast zone
LAST_HIT_BASE — kill an enemy base at ≤ BOMB_DAMAGE HP (urgency 3×)
HUNT_BASE     — navigate toward and bomb any enemy base
HUNT_AGENT    — kill a nearby low-HP enemy (suppressed in blind_mode)
COLLECT_TILE  — farm mission / resource / recon tiles
DEFEND        — intercept enemy approaching our base (suppressed in blind_mode)
EXPLORE       — push the fog-of-war frontier
RANDOM        — fallback (EV = 0)
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from enum import IntEnum, auto
from typing import Any, List, Optional, Tuple

from channels import (
    BOMB_DAMAGE, BASE_MAX_HP, AGENT_MAX_HP, BOMB_TIMER,
    ACTION_PLACE_BOMB, VC_MISSION, VC_RESOURCE, BOMB_COST, TOTAL_STEPS,
)
from world_model import WorldModel
from navigator import nav_field, bfs_actions
from combat import (
    approach_cells, multi_target_score,
    defensive_bomb_position,
    R_BASE_KILL, R_BASE_DAMAGE, R_AGENT_KILL, R_AGENT_DAMAGE,
)
import opponent_memory   # v1b86_v7: the one opponent-model knob lives here

CONTINUITY_MULTIPLIER = 2.0     # v1b86: strong nudge to FINISH a base, not wander to a tile
DEFEND_LOSS_AVG = 50.0
DEFEND_URGENCY_THRESHOLD = 0.8  # only when base is in blast zone (emergency)
DEFEND_URGENCY_MULTIPLIER = 10.0
GOAL_PERSISTENCE_TIMEOUT = 30  # steps on same goal before forced re-evaluation
TIME_URGENCY_START = 0.5        # start ramping urgency at this game fraction
TIME_URGENCY_MAX   = 2.5        # max multiplier at game end

# v1b81: geometric discount on EV by BFS distance. Replaces the older
# 1/(d+1) form so the planner is more far-sighted (e.g. at d=5 the new
# discount is 0.59 vs the old 0.17).
EV_DISCOUNT_GAMMA = 0.9

# v1b86: the contest pays absolute reward. A destroyed enemy base is worth
# ~150 (100 dmg + 50 bonus); a mission tile is +5. v1b81's planner scored
# them comparably and ended up a tile-farmer (0.6 bases/match). These two
# knobs make base destruction dominate:
#   - BASE_PRIORITY_MULT: flat multiplier on every base-attack EV
#   - EV_DISCOUNT_GAMMA_BASE: far gentler distance discount for bases, so a
#     base 12 tiles away still outranks a tile next to us (0.97^12=0.69 vs
#     0.9^12=0.28).
BASE_PRIORITY_MULT      = 4.0
EV_DISCOUNT_GAMMA_BASE  = 0.97

# v1b81 (replaced #4): anti-loop overvisit penalty for free-for-all.
# Goal target that we've been on >2 times in the last visit window gets EV cut.
LOOP_PENALTY_PER_VISIT = 0.15
LOOP_PENALTY_FLOOR     = 0.30   # never drop below 30% of original EV

# v1b86_v5: assault-magnet. Post-hotfix every attacker gets FULL +20 dmg
# (only +50 bonus splits), so a base others are already hitting is the
# best reward-per-bomb target. Multiply such bases' EV (ALL of them — incl.
# healthy contested, since +20/hit still applies — not just near-dead).
ASSAULT_MAGNET_MULT = 3.0

# v1b86_v1 #1: resource tiles are fractional base-kills, not +2 trinkets.
# A resource tile gives +2 flat AND amount(0.5) to the team pool; bomb_cost
# is 1.5, so it is 0.5/1.5 ≈ 0.33 of a bomb.  When bomb-limited (the agent's
# real constraint vs blind opponents — see audit), one bomb landed on a base
# is worth ~BOMB_DAMAGE damage + an amortised slice of the +50 destroy bonus.
# Modelling resources at their flat +2 is why v1b86 stays bomb-starved at
# ~3 base-kills (≈0.59).  Crediting the conversion value makes it farm enough
# bombs to convert 3-base play into 5-base play.
RESOURCE_AMOUNT = 0.5                       # config entities.resource.amount
V_BOMB = BOMB_DAMAGE + R_BASE_KILL / 5.0    # ~20 dmg + 1/5 of the kill bonus
BOMBS_PER_RESOURCE = RESOURCE_AMOUNT / BOMB_COST   # ≈ 0.333

# v1b86_v1 #7: hard endgame all-in — unspent bombs at truncation are pure
# waste, so past this step the agent dumps everything at bases.
ENDGAME_STEP = 185


def _disc(dist: int) -> float:
    if dist >= 9999:
        return 0.0
    if dist < 0:
        dist = 0
    return EV_DISCOUNT_GAMMA ** dist


def _disc_base(dist: int) -> float:
    """v1b86: gentle discount for base goals — distant bases stay top
    priority because their reward dwarfs anything nearby."""
    if dist >= 9999:
        return 0.0
    if dist < 0:
        dist = 0
    return EV_DISCOUNT_GAMMA_BASE ** dist


def _loop_factor(world: WorldModel, target: Optional[Tuple[int, int]],
                 is_base_target: bool = False) -> float:
    """718_audited E3: for base targets, aggregate visit count over the
    approach cells (we never visit the base cell itself). Old code always
    read visit_count(target), so the anti-loop penalty silently never fired
    for base goals — meaning thrashing between two bases got no damping."""
    if target is None:
        return 1.0
    if is_base_target:
        cells = approach_cells(world, *target)
        if cells:
            n = max(world.visit_count(c) for c in cells)
        else:
            n = world.visit_count(target)
    else:
        n = world.visit_count(target)
    if n <= 2:
        return 1.0
    factor = 1.0 - (n - 2) * LOOP_PENALTY_PER_VISIT
    return max(LOOP_PENALTY_FLOOR, factor)


class GoalType(IntEnum):
    # 718_audited: RESPAWN_CAMP kept as a RESERVED unused slot so ordinal
    # values stay backwards-compatible with the bc3 pipeline's
    # get_current_goal_index() supervision signal. It is no longer assigned
    # to any goal (the goal was mathematically unfireable: freeze=3 < fuse=5)
    # but the enum entry remains so other ordinals don't shift.
    FLEE          = auto()
    RESPAWN_CAMP  = auto()   # reserved/unused
    LAST_HIT_BASE = auto()
    HUNT_BASE     = auto()
    HUNT_AGENT    = auto()
    COLLECT_TILE  = auto()
    DEFEND        = auto()
    EXPLORE       = auto()
    RANDOM        = auto()


@dataclass
class GoalSpec:
    goal_type  : GoalType
    ev         : float
    target     : Optional[Tuple[int, int]] = None
    bomb_pos   : Optional[Tuple[int, int]] = None
    wait_steps : int                       = 0
    payload    : Any                       = None

    def __lt__(self, other: 'GoalSpec') -> bool:
        return self.ev < other.ev


# ---------------------------------------------------------------------------

def score_goals(
    world:          WorldModel,
    agent_pos:      Tuple[int, int],
    team_bombs:     int,
    team_resources: float,
    base_health:    float,
    agent_health:   float,
    action_mask:    list,
    step:           int,
    total_steps:    int = TOTAL_STEPS,
    current_goal:   Optional[GoalSpec] = None,
    agent_id:       str = "agent_0",
    agent_dir:      int = 0,
    blind_mode:     bool = True,
    assault_magnet: bool = False,
) -> List[GoalSpec]:
    """
    Score all applicable goals and return them sorted highest-EV first.
    """
    goals:  List[GoalSpec] = []
    ax, ay  = agent_pos
    danger  = world.dangerous_cells()
    can_bomb = (team_bombs > 0 and action_mask[ACTION_PLACE_BOMB])

    # v1b81: route around tiles an unfrozen enemy could bomb next turn, when
    # an alternative path exists. Falls back to plain `danger` if unreachable.
    enemy_threat = world.enemy_bomb_threat_cells()
    soft_danger = danger | enemy_threat

    # v1b86_v1 #2: one turn-aware BFS per avoid-set per tick (not one per
    # goal). Costs are real tick counts incl. turns, so goal ranking is
    # correct. Soft field first (route around enemy-bomb threat); fall back
    # to the hard-danger field if a goal is only reachable through threat.
    # v15: pass dest_wall_cost so the goal-scoring BFS treats destructible
    # walls as crossable at +BOMB_TIMER+1 ticks (place-bomb + fuse + walk-
    # through). Goals beyond walls now get realistic distances rather than
    # being treated as unreachable; planner can rank them correctly.
    # Hard-field stays untouched (used for danger-fallback routing).
    _soft_field = nav_field(world, agent_pos, agent_dir, avoid=soft_danger,
                            dest_wall_cost=BOMB_TIMER + 1)
    _hard_field = nav_field(world, agent_pos, agent_dir, avoid=danger)

    def _dist(p: Tuple[int, int]) -> int:
        d = _soft_field.get(p)
        if d is not None:
            return d
        d = _hard_field.get(p)
        if d is not None:
            return d
        # goal itself may sit in danger — bfs_actions exempts goal from avoid
        _a, c = bfs_actions(world, agent_pos, agent_dir, {p}, avoid=danger)
        return c

    def _dist_any(ps: List[Tuple[int, int]]) -> int:
        best = 9999
        for p in ps:
            d = _soft_field.get(p)
            if d is None:
                d = _hard_field.get(p)
            if d is not None and d < best:
                best = d
        if best < 9999:
            return best
        _a, c = bfs_actions(world, agent_pos, agent_dir, set(ps), avoid=danger)
        return c

    # Time urgency: late-game favour offensive goals to close out
    progress = step / max(1, total_steps)
    if progress <= TIME_URGENCY_START:
        time_urgency = 1.0
    else:
        t = (progress - TIME_URGENCY_START) / (1.0 - TIME_URGENCY_START)
        time_urgency = 1.0 + (TIME_URGENCY_MAX - 1.0) * t

    # ----------------------------------------------------------------
    # 1. FLEE — always wins if we're in a blast zone
    # ----------------------------------------------------------------
    if agent_pos in danger:
        return [GoalSpec(GoalType.FLEE, ev=1e9)]

    # 718_audited: RESPAWN_CAMP block removed (combat.respawn_camp_shot was
    # mathematically unsatisfiable: required frozen_ticks >= BOMB_TIMER=5,
    # but env's FREEZE_TURNS=3). Dead code regardless of blind_mode.

    # ----------------------------------------------------------------
    # 3. HUNT_AGENT — kill a nearby low-HP enemy agent
    # v1b86_v1 #4: suppressed vs blind (see note above).
    # ----------------------------------------------------------------
    # v17 (v15): HUNT_AGENT enabled in blind_mode too. Strict gates
    # (hp<=20 AND dist<=3) keep firing rate bounded.
    if can_bomb:
        for eid, enemy in world.enemies.items():
            hp = enemy.hp * AGENT_MAX_HP
            if hp > BOMB_DAMAGE:
                continue
            dist = _dist(enemy.pos)
            if dist < 9999 and dist <= 3:
                ev = (R_AGENT_KILL + BOMB_DAMAGE * R_AGENT_DAMAGE) * _disc(dist)
                ev *= 2.0   # urgency: eliminate the threat
                ev *= _loop_factor(world, enemy.pos)
                goals.append(GoalSpec(
                    GoalType.HUNT_AGENT, ev=ev, target=enemy.pos, payload=eid,
                ))

    # ----------------------------------------------------------------
    # Vengeance multiplier (applied to all base-attack goals when base is dead)
    # ----------------------------------------------------------------
    vengeance = 1.0
    if base_health <= 0:
        vengeance = 2.0   # no base left: pure kamikaze attack mode

    # v1b86_v7 GAMBLE: HARVEST↔HUNT mode switch. h∈[0,1] from contention
    # (0 pre-warmup / high-contention ⇒ exactly v5). HARVEST damps non-
    # LAST_HIT base EV and boosts tile EV so we farm the safe income the
    # field leaves on the table instead of trekking to far winner-take-all
    # bases. LAST_HIT is EXEMPT (cheap guaranteed +150 always taken).
    _h = opponent_memory.harvest_factor()
    base_mult = 1.0 - _h * (1.0 - opponent_memory.BASE_DAMP)   # 1→DAMP
    tile_mult = 1.0 + _h * (opponent_memory.TILE_BOOST - 1.0)  # 1→BOOST

    # ----------------------------------------------------------------
    # 4. LAST_HIT_BASE — one bomb kill on a near-dead base
    # 718_innov Feature 2: ALSO consider bases that will be near-dead at
    # ARRIVAL TIME based on observed HP-drop rate (others are bombing it
    # too). predict_base_hp_at returns HP at (current_step + dist + fuse),
    # the moment our bomb would detonate. If predicted HP <= BOMB_DAMAGE,
    # treat as LAST_HIT opportunity even if CURRENT HP is higher.
    # ----------------------------------------------------------------
    if can_bomb:
        for base_pos, hp_frac in world.enemy_bases.items():
            hp_now = hp_frac * BASE_MAX_HP
            # Current-HP-based LAST_HIT (existing behaviour)
            is_last_hit_now = hp_now <= BOMB_DAMAGE
            # Predictive: estimate HP at our bomb's detonation time
            cells = approach_cells(world, *base_pos)
            if not cells:
                continue
            dist = _dist_any(cells)
            if dist >= 9999:
                continue
            arrival_step = world.step + dist + BOMB_TIMER
            predicted_hp_frac = world.predict_base_hp_at(base_pos, arrival_step)
            predicted_hp = predicted_hp_frac * BASE_MAX_HP
            is_last_hit_pred = predicted_hp <= BOMB_DAMAGE * 1.6 and predicted_hp > 0  # ffegv: vulture softened bases
            # Fire LAST_HIT if either current or predicted HP is near-dead.
            if is_last_hit_now or is_last_hit_pred:
                # Use whichever HP is more relevant for damage value
                hp_for_score = hp_now if is_last_hit_now else predicted_hp
                ev = (R_BASE_KILL + hp_for_score * R_BASE_DAMAGE) * _disc_base(dist)
                ev *= 5.0   # ffegv: aggressively steal the killing blow
                ev *= BASE_PRIORITY_MULT
                # v7: LAST_HIT is EXEMPT from the harvest damp — a
                # near-dead base is a cheap guaranteed +150, always take.
                ev *= time_urgency * vengeance
                ev *= _loop_factor(world, base_pos, is_base_target=True)
                if (current_goal and current_goal.target == base_pos and
                        current_goal.goal_type in (GoalType.LAST_HIT_BASE, GoalType.HUNT_BASE)):
                    ev *= CONTINUITY_MULTIPLIER
                if assault_magnet and world.base_under_assault(base_pos):
                    ev *= ASSAULT_MAGNET_MULT   # v5: pile on, full +20/hit
                goals.append(GoalSpec(
                    GoalType.LAST_HIT_BASE, ev=ev, target=base_pos,
                ))

    # ----------------------------------------------------------------
    # 4. HUNT_BASE — damage / kill any confirmed enemy base
    # ----------------------------------------------------------------
    if can_bomb:
        for base_pos, hp_frac in world.enemy_bases.items():
            hp    = hp_frac * BASE_MAX_HP
            cells = approach_cells(world, *base_pos)
            dist  = _dist_any(cells)
            if dist >= 9999:
                continue
            bombs_needed    = math.ceil(hp / BOMB_DAMAGE)
            damage_possible = min(team_bombs, bombs_needed) * BOMB_DAMAGE
            ev_raw          = (R_BASE_KILL + hp * R_BASE_DAMAGE
                               if team_bombs >= bombs_needed
                               else min(damage_possible, hp) * R_BASE_DAMAGE)
            hp_urgency = 1.0 + (1.0 - hp_frac) * 2.0   # prefer weaker bases
            ev         = ev_raw * hp_urgency * _disc_base(dist)
            ev *= BASE_PRIORITY_MULT
            ev *= base_mult                        # v7: HARVEST base damp
            ev *= time_urgency * vengeance
            ev *= _loop_factor(world, base_pos, is_base_target=True)
            if (current_goal and current_goal.target == base_pos and
                    current_goal.goal_type in (GoalType.LAST_HIT_BASE, GoalType.HUNT_BASE)):
                ev *= CONTINUITY_MULTIPLIER
            if assault_magnet and world.base_under_assault(base_pos):
                ev *= ASSAULT_MAGNET_MULT   # v5: co-attack — full +20/hit
            goals.append(GoalSpec(GoalType.HUNT_BASE, ev=ev, target=base_pos))

        # Symmetry-predicted bases (unconfirmed) — high-confidence targets worth bombing
        for guess_pos in world.candidate_enemy_bases():
            if guess_pos in world.enemy_bases:
                continue
            dist = _dist(guess_pos)
            if dist < 9999:
                # Sym guess is speculative — give it a reduced multiplier
                # (still aggressive, but confirmed bases outrank guesses).
                ev = (R_BASE_KILL + BASE_MAX_HP * R_BASE_DAMAGE) * _disc_base(dist)
                ev *= BASE_PRIORITY_MULT * 0.6
                ev *= base_mult                    # v7: HARVEST base damp
                ev *= time_urgency * vengeance
                ev *= _loop_factor(world, guess_pos, is_base_target=True)
                if assault_magnet and world.base_under_assault(guess_pos):
                    ev *= ASSAULT_MAGNET_MULT   # v5: co-attack predicted too
                goals.append(GoalSpec(GoalType.HUNT_BASE, ev=ev, target=guess_pos))

    # ----------------------------------------------------------------
    # 5. COLLECT_TILE — harvest available tiles
    # ----------------------------------------------------------------
    # Resource scarcity: when team resources are low, tiles become more
    # important (each bomb costs 1.5, base generates 0.1/tick).
    resource_scarcity = 1.0
    if team_resources < 3.0:
        resource_scarcity = 1.0 + (3.0 - team_resources) * 0.5

    # v1b86_v1 #1: are we bomb-limited? (the real constraint vs blind).
    # bomb_demand = bombs still needed to clear every known/predicted base;
    # predicted bases assumed full HP (5 bombs). If we hold fewer bombs than
    # that, each resource tile's 0.33-of-a-bomb conversion value is live.
    _cand = world.candidate_enemy_bases()
    _bomb_demand = 0
    for _bp in _cand:
        _hpf = world.enemy_bases.get(_bp)
        if _hpf is None:
            _bomb_demand += 5
        else:
            _bomb_demand += max(1, math.ceil(_hpf * BASE_MAX_HP / BOMB_DAMAGE))
    bomb_limited = bool(_cand) and team_bombs < _bomb_demand
    resource_bomb_ev = (BOMBS_PER_RESOURCE * V_BOMB) if bomb_limited else 0.0

    from channels import VC_RECON
    for tile_pos, ch, reward in world.available_tiles():
        if tile_pos in danger:
            continue   # selfbomb fix 2: never chase a tile sitting inside a pending
                       # blast (incl. our own) — it survives the blast; grab it after.
        dist = _dist(tile_pos)
        if dist < 9999:
            raw = reward
            if ch == VC_RECON:
                # v1b81: info-value bonus — recon reveals fog around it.
                # Count UNKNOWN cells in a 3-tile box around the tile;
                # each is worth ~0.4 of expected future-decision value.
                tx, ty = tile_pos
                unrevealed = 0
                for ox in range(-3, 4):
                    for oy in range(-3, 4):
                        cx, cy = tx + ox, ty + oy
                        if (0 <= cx < world.grid_size and 0 <= cy < world.grid_size
                                and world.cell_type[cy, cx] == 0):
                            unrevealed += 1
                raw += unrevealed * 0.4
            if ch == VC_RESOURCE:
                raw += resource_bomb_ev   # #1: fractional base-kill value
            ev = raw * resource_scarcity * _disc(dist)
            if ch == VC_MISSION:
                ev *= 3.5   # farmplus2: harder mission push
            ev *= tile_mult                        # v7: HARVEST tile boost
            ev *= _loop_factor(world, tile_pos)
            goals.append(GoalSpec(GoalType.COLLECT_TILE, ev=ev, target=tile_pos))

    # ----------------------------------------------------------------
    # 6. DEFEND — protect our base from imminent threat (skip if base is already dead)
    # v1b86_v1 #4: also suppressed vs blind — blind opponents rarely mount a
    # real base assault, and the v1b86 audit already found DEFEND net-negative
    # (returning home costs more offense than the -50 it saves).
    # ----------------------------------------------------------------
    # v21: CRITICAL-DEFENSE return-to-base.
    # Original audit said return-to-base is net-negative — but that was
    # with weak self-play opponents. On real LB the user sees base
    # destruction frequently. -50 own_base + ~80 damage = -130 reward
    # per occurrence. If defense saves the base even 30% of the time
    # when triggered, expected value is strongly positive.
    # Strict gates so it only fires in TRUE emergencies (base actually
    # dying, threat real, reachable):
    #   - base_health <= 40 (base already lost 60% HP — actually dying)
    #   - threat >= 0.3 (concrete threat, not just nearby enemy)
    #   - dist to base <= 8 (we can plausibly make it back in time)
    # Local: rarely fires (random opponents don't bomb our base hard).
    # LB: fires when base is dying — exactly when we need to defend.
    if base_health > 0:
        threat = world.threat_level_to_base()

        # v21: CRITICAL return-to-base (was: disabled in blind_mode)
        if (threat >= 0.3 and world.ally_base
                and base_health <= 40):
            dist_b = _dist(world.ally_base)
            if dist_b < 9999 and dist_b <= 8:
                # EV: save the base (avoid -50 + remaining damage stream)
                potential_save = 50.0 + min(80.0, base_health)
                ev_a = potential_save * threat * _disc(dist_b)
                ev_a *= 1.5   # urgency
                goals.append(GoalSpec(
                    GoalType.DEFEND, ev=ev_a, target=world.ally_base,
                ))

        # v17 (v12): INTERCEPT-only DEFEND enabled in blind_mode, tight cap.
        if threat > 0.1 and world.ally_base and can_bomb:
            def_pos = defensive_bomb_position(world, agent_pos)
            if def_pos:
                dist_d = _dist(def_pos)
                if dist_d <= 3:
                    s    = multi_target_score(world, *def_pos, agent_pos)
                    ev_b = (s + threat * R_AGENT_KILL) * _disc(dist_d)
                    goals.append(GoalSpec(
                        GoalType.DEFEND, ev=ev_b,
                        target=def_pos, bomb_pos=def_pos,
                    ))

    # ----------------------------------------------------------------
    # 7. EXPLORE
    # ----------------------------------------------------------------
    frontier = world.unexplored_frontier()
    if frontier:
        frontier.sort(key=lambda p: abs(p[0] - ax) + abs(p[1] - ay))
        # Exclude current position so dist is never 0 (already here = nothing to do)
        frontier_not_here = [p for p in frontier if p != agent_pos]
        if frontier_not_here:
            dist_f = _dist_any(frontier_not_here[:6])
            if dist_f < 9999:
                n_unknown_bases = max(0, 5 - len(world.enemy_bases))
                # Low coefficient so exploration doesn't override better goals
                ev_explore = n_unknown_bases * (R_BASE_KILL + BASE_MAX_HP) * 0.02
                ev_explore *= _disc(dist_f)
                ev_explore /= time_urgency  # explore less attractive late-game
                goals.append(GoalSpec(
                    GoalType.EXPLORE, ev=max(ev_explore, 0.05),
                    target=frontier_not_here[0],
                ))

    # ----------------------------------------------------------------
    # 8. RANDOM fallback
    # ----------------------------------------------------------------
    goals.append(GoalSpec(GoalType.RANDOM, ev=0.0))

    goals.sort(key=lambda g: g.ev, reverse=True)
    return goals
