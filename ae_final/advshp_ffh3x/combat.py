"""
combat.py — Offensive and defensive bomb intelligence.

Public API
----------
approach_cells(world, bx, by)
    Walkable cells whose blast actually hits (bx, by).

multi_target_score(world, bomb_x, bomb_y, agent_pos)
    Expected reward of placing a bomb at (bomb_x, bomb_y).

best_bomb_positions(world, agent_pos, max_reach, top_k)
    Scan reachable cells and return ranked bomb placement sites.

defensive_bomb_position(world, agent_pos)
    Bomb placement that intercepts an enemy approaching our base.
"""

from __future__ import annotations
from collections import deque
from typing import List, Optional, Set, Tuple

import numpy as np

from channels import (
    BOMB_DAMAGE, BASE_MAX_HP, AGENT_MAX_HP, BLAST_RADIUS, BOMB_TIMER,
)
from world_model import WorldModel, CARDINALS

# Reward constants (must match environment config)
R_BASE_KILL       = 50.0
R_BASE_DAMAGE     = 1.0    # per damage point
R_AGENT_DAMAGE    = 1.0
R_AGENT_KILL      = 15.0   # calibration fix: env's attack_kill is 15 (dataclass default), not 30
PENALTY_OWN_BASE  = 70.0   # heavy disincentive for hitting our own base


# ---------------------------------------------------------------------------

def approach_cells(world: WorldModel, bx: int, by: int) -> List[Tuple[int, int]]:
    """
    Return all walkable cells whose wall-aware blast covers (bx, by).
    Uses Chebyshev radius (square, not Manhattan diamond).
    """
    cells = []
    for dx in range(-BLAST_RADIUS, BLAST_RADIUS + 1):
        for dy in range(-BLAST_RADIUS, BLAST_RADIUS + 1):
            cx, cy = bx + dx, by + dy
            if (cx, cy) == (bx, by):
                continue
            if not world.is_walkable(cx, cy):
                continue
            if (bx, by) in set(world.get_blast_cells(cx, cy)):
                cells.append((cx, cy))
    return cells


def multi_target_score(
    world:     WorldModel,
    bomb_x:    int,
    bomb_y:    int,
    agent_pos: Tuple[int, int],
    base_dead: bool = False,
) -> float:
    """
    Expected reward of placing a bomb at (bomb_x, bomb_y).

    Rewards:
      + Damaging / killing enemy bases (using known HP)
      + Damaging / killing enemy agents (using predicted positions)

    Penalties:
      - Hitting our own base (heavy)
      - Getting caught in our own blast

    When base_dead=True the own-base and self-blast penalties are removed
    (no base left to protect, nothing to lose).

    718_audited: previous code assumed env chain-detonates bombs (unioned
    blasts of nearby bombs). Empirical probe (best_rule_agents/_probe_chain_
    bombs.py) confirms bombs DO NOT chain in this env — they're Attackers,
    not Defenders, so other bombs' blasts can't damage them. The chain
    union was overestimating blast coverage near existing bombs. Removed.
    """
    blast: Set[Tuple[int, int]] = set(world.get_blast_cells(bomb_x, bomb_y))
    score  = 0.0

    # Enemy bases
    # 718_innov Feature 3: if a base is already covered by our own pending
    # bomb's blast, our pending bomb fires before our new bomb (its fuse
    # is shorter). Subtract pending damage from base HP so we don't
    # double-credit. If our pending bomb already finishes the base, the
    # new bomb is wasted on it (don't credit).
    for base_pos, hp_frac in world.enemy_bases.items():
        if base_pos in blast:
            current_hp = hp_frac * BASE_MAX_HP
            if world.target_covered_by_own_bomb(base_pos):
                effective_hp = max(0.0, current_hp - BOMB_DAMAGE)
            else:
                effective_hp = current_hp
            if effective_hp <= 0.0:
                continue   # pending bomb finishes this base; skip
            damage = min(BOMB_DAMAGE, effective_hp)
            score += damage * R_BASE_DAMAGE
            if effective_hp <= BOMB_DAMAGE:
                score += R_BASE_KILL

    # v15: enemy agent scoring uses 3-horizon prediction. Original checked
    # only current pos + 1-step, but bombs detonate at BOMB_TIMER ticks
    # later — so a moving enemy reachable at detonation was scored 0,
    # under-bombing real intercept opportunities. Three candidates:
    #   - current (static enemies)
    #   - 1-step ahead (just-moved enemies)
    #   - BOMB_TIMER ahead (where enemy actually IS at detonation)
    # 718_audited fix: dedup PER-ENEMY (break after first horizon match).
    # Old code used a shared per-CELL `counted` set, which (a) over-counted
    # the same enemy when their h=0/h=1/h=fuse positions differed and all
    # landed in blast, and (b) under-counted when two different enemies
    # predicted into the same cell.
    # NOTE: frozen enemies ARE still counted. Empirically tested skipping
    # them (env's damage_phase skips frozen defenders) and it REGRESSED
    # by ~150 mean Δ in paired eval. The over-counting acts as a useful
    # "go bomb this cluster" heuristic — by the time the bomb detonates,
    # frozen enemies have respawned and may still be in/near the blast.
    # Keep over-counting as it produces better deployment behavior.
    for enemy in world.enemies.values():
        for h in (0, 1, BOMB_TIMER):
            test_pos = enemy.pos if h == 0 else enemy.predicted_pos(h)
            if test_pos in blast:
                score += BOMB_DAMAGE * R_AGENT_DAMAGE
                if enemy.hp * AGENT_MAX_HP <= BOMB_DAMAGE:
                    score += R_AGENT_KILL
                break   # this enemy already counted; move to next

    # v1b86 AUDIT FIX: FFA same-team filter → own bomb cannot damage our
    # base or ourselves (verified). The old PENALTY_OWN_BASE (-70) and
    # self-blast (-20) modelled damage that never happens, making the agent
    # refuse strong bomb placements near home. Removed.

    # Distance discount
    dist   = abs(bomb_x - agent_pos[0]) + abs(bomb_y - agent_pos[1])
    score /= max(1.0, float(dist + 1))
    return score


def best_bomb_positions(
    world:     WorldModel,
    agent_pos: Tuple[int, int],
    max_reach: int = 5,
    top_k:     int = 3,
) -> List[Tuple[float, Tuple[int, int]]]:
    """
    BFS over walkable cells within max_reach steps and score each as a
    potential bomb placement site. Returns sorted list (best first) of
    (score, (x, y)).
    """
    visited    = {agent_pos}
    queue      = deque([(agent_pos, 0)])
    candidates = []

    while queue:
        pos, dist = queue.popleft()
        if dist >= max_reach:
            continue
        for dx, dy in CARDINALS:
            nx, ny = pos[0] + dx, pos[1] + dy
            npos   = (nx, ny)
            if npos in visited or not world.is_walkable(nx, ny):
                continue
            visited.add(npos)
            queue.append((npos, dist + 1))
            s = multi_target_score(world, nx, ny, agent_pos)
            if s > 0:
                candidates.append((s, npos))

    # Also score the current cell
    s = multi_target_score(world, agent_pos[0], agent_pos[1], agent_pos)
    if s > 0:
        candidates.append((s, agent_pos))

    candidates.sort(reverse=True)
    return candidates[:top_k]


def defensive_bomb_position(
    world:     WorldModel,
    agent_pos: Tuple[int, int],
) -> Optional[Tuple[int, int]]:
    """
    Find a cell near our base where placing a bomb NOW will intercept
    the most-threatening approaching enemy in BOMB_TIMER steps.

    v1b81: score each unfrozen enemy by manhattan-proximity + velocity-
    toward-base, then predict their position by walking the BFS path to
    our base for BOMB_TIMER ticks. More accurate than linear velocity
    extrapolation against path-following enemies.
    """
    from navigator import bfs   # lazy: combat <-> navigator would cycle at top
    if world.ally_base is None or not world.enemies:
        return None

    bx, by  = world.ally_base

    best_enemy = None
    best_threat = -1.0
    for e in world.enemies.values():
        if e.frozen_ticks > 0:
            continue
        manh = abs(e.pos[0] - bx) + abs(e.pos[1] - by)
        if manh > 6:
            continue
        vx, vy = e.velocity()
        toward = 1.0 if (vx * (bx - e.pos[0]) + vy * (by - e.pos[1])) > 0 else 0.0
        threat = (6 - manh) + 2.0 * toward
        if threat > best_threat:
            best_threat, best_enemy = threat, e
    if best_enemy is None:
        return None

    cur = best_enemy.pos
    for _ in range(BOMB_TIMER):
        path = bfs(world, cur, world.ally_base, avoid=None)
        if not path or len(path) < 2:
            break
        cur = path[1]
        if cur == world.ally_base:
            break
    pred_x, pred_y = cur
    best_pos, best_score = None, -1.0

    for dx in range(-BLAST_RADIUS, BLAST_RADIUS + 1):
        for dy in range(-BLAST_RADIUS, BLAST_RADIUS + 1):
            if abs(dx) + abs(dy) > BLAST_RADIUS:
                continue
            cx, cy = pred_x + dx, pred_y + dy
            if not world.is_walkable(cx, cy):
                continue
            if (pred_x, pred_y) not in set(world.get_blast_cells(cx, cy)):
                continue
            if world.ally_base in set(world.get_blast_cells(cx, cy)):
                continue
            agent_dist = abs(cx - agent_pos[0]) + abs(cy - agent_pos[1])
            if agent_dist > BOMB_TIMER:
                continue
            s = 1.0 / (agent_dist + 1)
            if s > best_score:
                best_score, best_pos = s, (cx, cy)

    return best_pos
