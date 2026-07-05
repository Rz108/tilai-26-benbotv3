"""
navigator.py — BFS pathfinding with wall-aware bomb-zone avoidance.
"""

from __future__ import annotations
import heapq
import random
from collections import deque
from typing import List, Optional, Set, Tuple

from channels import (
    ACTION_FORWARD, ACTION_BACKWARD, ACTION_LEFT, ACTION_RIGHT,
    ACTION_STAY, DELTA_TO_ACTION, MOVE_DELTA, BOMB_TIMER,
    DIR_RIGHT, DIR_DOWN, DIR_LEFT, DIR_UP,
)
from world_model import WorldModel

CARDINALS = [(1, 0), (-1, 0), (0, 1), (0, -1)]

# ---------------------------------------------------------------------------
# v1b86_v1 #2: turn-aware shortest path.
# The env charges 1 tick for FORWARD/BACKWARD (moves 1 cell) and 1 tick for
# LEFT/RIGHT (a 90° turn, no move).  Plain cell-BFS ignores the turn tick, so
# its distances are wrong and the planner mis-ranks goals (a "near" base behind
# 3 turns is farther in *actions* than a "far" base down a straight corridor).
# We BFS over the (x, y, facing) state graph instead — every edge costs exactly
# 1 tick, so plain BFS yields the true minimal action count, and the first
# action on the path is directly executable (no greedy turn waste).
# ---------------------------------------------------------------------------
_DIR_DELTA = {DIR_RIGHT: (1, 0), DIR_DOWN: (0, 1), DIR_LEFT: (-1, 0), DIR_UP: (0, -1)}


def _state_neighbors(world: WorldModel, x: int, y: int, d: int):
    """Yield (action, nx, ny, nd, is_move) for the 4 primitive actions."""
    fdx, fdy = _DIR_DELTA[d]
    yield (ACTION_FORWARD,  x + fdx, y + fdy, d, True)
    bdx, bdy = _DIR_DELTA[(d + 2) % 4]
    yield (ACTION_BACKWARD, x + bdx, y + bdy, d, True)
    yield (ACTION_LEFT,  x, y, (d + 3) % 4, False)   # env: dir = (dir+3)%4
    yield (ACTION_RIGHT, x, y, (d + 1) % 4, False)   # env: dir = (dir+1)%4


def bfs_actions(
    world:        WorldModel,
    start:        Tuple[int, int],
    start_dir:    int,
    goals:        Set[Tuple[int, int]],
    avoid:        Optional[Set[Tuple[int, int]]] = None,
    reward_cells: Optional[Set[Tuple[int, int]]] = None,
) -> Tuple[Optional[int], int]:
    """Turn-aware search. Returns (first_action, tick_cost).

    v16: optional `reward_cells` enables reward-collecting routing.
    When provided, edges INTO a reward cell cost 1 tick (normal); edges
    into non-reward cells cost 2. The agent thus naturally prefers paths
    that pass through reward tiles on the way to the goal, picking them
    up for free without taking unbounded detours. Safety unchanged —
    cells in `avoid` are still blocked.

    Backward-compatible: reward_cells=None gives identical results to
    the original BFS (unweighted, deque-based search).
    """
    goal_set = set(goals)
    if not goal_set:
        return None, 9999
    if start in goal_set:
        return None, 0
    blocked = {b for b in (avoid or ()) if b not in goal_set}

    init = (start[0], start[1], start_dir)
    parent: dict = {init: (None, None)}

    if not reward_cells:
        # Unweighted path — keep original deque BFS for backward-compat.
        queue = deque([init])
        while queue:
            x, y, d = queue.popleft()
            for act, nx, ny, nd, is_move in _state_neighbors(world, x, y, d):
                if is_move:
                    if not (0 <= nx < world.grid_size and 0 <= ny < world.grid_size):
                        continue
                    if not world.can_step(x, y, nx, ny):
                        continue
                    if (nx, ny) in blocked:
                        continue
                ns = (nx, ny, nd)
                if ns in parent:
                    continue
                parent[ns] = ((x, y, d), act)
                if (nx, ny) in goal_set:
                    actions = []
                    cur = ns
                    while parent[cur][0] is not None:
                        prev, a = parent[cur]
                        actions.append(a)
                        cur = prev
                    return actions[-1], len(actions)
                queue.append(ns)
        return None, 9999

    # Weighted variant — Dijkstra over (x, y, dir) states.
    rcells = set(reward_cells)
    dist_s: dict = {init: 0}
    counter = 0
    heap: List = [(0, counter, start[0], start[1], start_dir)]
    while heap:
        base, _, x, y, d = heapq.heappop(heap)
        if base > dist_s.get((x, y, d), 1 << 30):
            continue
        for act, nx, ny, nd, is_move in _state_neighbors(world, x, y, d):
            step_cost = 1   # rotation
            if is_move:
                if not (0 <= nx < world.grid_size and 0 <= ny < world.grid_size):
                    continue
                if not world.can_step(x, y, nx, ny):
                    continue
                if (nx, ny) in blocked:
                    continue
                # Reward cells: cheap (1); other cells: normal (2).
                # 2x penalty on non-reward cells is enough to pull paths
                # through reward tiles without inviting unbounded detours.
                step_cost = 1 if (nx, ny) in rcells else 2
            new_cost = base + step_cost
            ns = (nx, ny, nd)
            if new_cost < dist_s.get(ns, 1 << 30):
                dist_s[ns] = new_cost
                parent[ns] = ((x, y, d), act)
                if (nx, ny) in goal_set:
                    actions = []
                    cur = ns
                    while parent[cur][0] is not None:
                        prev, a = parent[cur]
                        actions.append(a)
                        cur = prev
                    return actions[-1], len(actions)
                counter += 1
                heapq.heappush(heap, (new_cost, counter, nx, ny, nd))
    return None, 9999


def nav_field(
    world:          WorldModel,
    start:          Tuple[int, int],
    start_dir:      int,
    avoid:          Optional[Set[Tuple[int, int]]] = None,
    dest_wall_cost: Optional[int] = None,
) -> dict:
    """One BFS from (start, start_dir) over all (x, y, dir) states.
    Returns {(x, y): min_tick_cost} — reused for every goal-distance query
    in a tick so the planner pays one BFS, not one-per-goal.

    v15 (dest-wall-aware): if `dest_wall_cost` is not None, destructible
    walls become CROSSABLE with extra cost `dest_wall_cost` (typically
    BOMB_TIMER+1, modelling "place bomb + wait for fuse + walk through").
    The BFS becomes weighted, so we use a priority queue (Dijkstra-style)
    instead of the deque. Structural walls remain impassable.

    Backward-compatible: dest_wall_cost=None gives identical results to
    the original BFS (dest walls impassable, all edges cost 1)."""
    blocked = set(avoid or ())
    init = (start[0], start[1], start_dir)
    dist_s: dict = {init: 0}
    cell: dict = {start: 0}
    # Heap entries: (cost, tiebreak, x, y, dir). Tiebreaker prevents tuple
    # comparison on the dir int when costs collide.
    counter = 0
    heap: List = [(0, counter, start[0], start[1], start_dir)]
    while heap:
        base, _, x, y, d = heapq.heappop(heap)
        if base > dist_s.get((x, y, d), 1 << 30):
            continue
        for act, nx, ny, nd, is_move in _state_neighbors(world, x, y, d):
            step_cost = 1
            if is_move:
                # Bounds check first — guarantees termination even when
                # struct_edges hasn't been populated with border walls yet
                # (eg. first BFS before world.update has observed borders).
                gs = world.grid_size
                if not (0 <= nx < gs and 0 <= ny < gs):
                    continue
                # Wall handling: structural always blocks; destructible
                # depends on the cost-flag.
                edge = frozenset({(x, y), (nx, ny)})
                if edge in world.struct_edges:
                    continue
                if edge in world.dest_edges:
                    if dest_wall_cost is None:
                        continue
                    step_cost = 1 + int(dest_wall_cost)
                if (nx, ny) in blocked:
                    continue
            ns = (nx, ny, nd)
            new_cost = base + step_cost
            if new_cost < dist_s.get(ns, 1 << 30):
                dist_s[ns] = new_cost
                counter += 1
                heapq.heappush(heap, (new_cost, counter, nx, ny, nd))
                prev = cell.get((nx, ny))
                if prev is None or new_cost < prev:
                    cell[(nx, ny)] = new_cost
    return cell


def nav_step(
    world:        WorldModel,
    pos:          Tuple[int, int],
    direction:    int,
    goals,
    avoid:        Optional[Set[Tuple[int, int]]],
    action_mask:  list,
    reward_cells: Optional[Set[Tuple[int, int]]] = None,
) -> Optional[int]:
    """Turn-aware replacement for `path_to_action(bfs(...))`.
    Returns a mask-legal action toward the nearest goal, or None if
    unreachable / already there (caller falls through, as with old bfs).

    v16: optional `reward_cells` for reward-collecting routing — passes
    through to bfs_actions which weights non-reward steps 2x, so the
    chosen path naturally picks up rewards on the way."""
    if isinstance(goals, tuple):
        goals = {goals}
    act, _cost = bfs_actions(world, pos, direction, set(goals),
                             avoid=avoid, reward_cells=reward_cells)
    if act is None:
        return None
    if action_mask[act]:
        return act
    for a in (ACTION_FORWARD, ACTION_BACKWARD, ACTION_LEFT, ACTION_RIGHT):
        if action_mask[a]:
            return a
    return ACTION_STAY


def manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


# ---------------------------------------------------------------------------
# Core BFS
# ---------------------------------------------------------------------------

def bfs(
    world: WorldModel,
    start: Tuple[int, int],
    goal:  Tuple[int, int],
    avoid: Optional[Set[Tuple[int, int]]] = None,
) -> Optional[List[Tuple[int, int]]]:
    """BFS from start to goal. Returns full path or None if unreachable."""
    if start == goal:
        return [start]

    blocked = (avoid or set()) - {goal}
    queue   = deque([[start]])
    visited = {start}

    while queue:
        path = queue.popleft()
        x, y = path[-1]
        for dx, dy in CARDINALS:
            nx, ny = x + dx, y + dy
            npos   = (nx, ny)
            if npos in visited:
                continue
            if not world.can_step(x, y, nx, ny):
                continue
            if npos in blocked:
                continue
            new_path = path + [npos]
            if npos == goal:
                return new_path
            visited.add(npos)
            queue.append(new_path)

    return None


def bfs_to_any(
    world: WorldModel,
    start: Tuple[int, int],
    goals: List[Tuple[int, int]],
    avoid: Optional[Set[Tuple[int, int]]] = None,
) -> Optional[List[Tuple[int, int]]]:
    """BFS to the nearest reachable goal from a list."""
    goal_set = {g for g in goals if world.is_walkable(*g)}
    if not goal_set:
        return None
    if start in goal_set:
        return [start]

    blocked = (avoid or set()) - goal_set
    queue   = deque([[start]])
    visited = {start}

    while queue:
        path = queue.popleft()
        x, y = path[-1]
        for dx, dy in CARDINALS:
            nx, ny = x + dx, y + dy
            npos   = (nx, ny)
            if npos in visited:
                continue
            if not world.can_step(x, y, nx, ny):
                continue
            if npos in blocked:
                continue
            new_path = path + [npos]
            if npos in goal_set:
                return new_path
            visited.add(npos)
            queue.append(new_path)

    return None


def bfs_distance(
    world: WorldModel,
    start: Tuple[int, int],
    goal:  Tuple[int, int],
    avoid: Optional[Set[Tuple[int, int]]] = None,
) -> int:
    """Returns BFS distance to a single goal, or 9999 if unreachable."""
    path = bfs(world, start, goal, avoid=avoid)
    return (len(path) - 1) if path else 9999


def bfs_to_any_distance(
    world: WorldModel,
    start: Tuple[int, int],
    goals: List[Tuple[int, int]],
    avoid: Optional[Set[Tuple[int, int]]] = None,
) -> int:
    """Returns BFS distance to the nearest reachable goal, or 9999."""
    path = bfs_to_any(world, start, goals, avoid=avoid)
    return (len(path) - 1) if path else 9999


# ---------------------------------------------------------------------------
# Path → Action conversion
# ---------------------------------------------------------------------------

def path_to_action(
    path:        List[Tuple[int, int]],
    direction:   int,
    action_mask: list,
) -> int:
    if len(path) < 2:
        return ACTION_STAY

    x0, y0 = path[0]
    x1, y1 = path[1]
    dx, dy  = x1 - x0, y1 - y0

    ideal = DELTA_TO_ACTION[direction].get((dx, dy))
    if ideal is not None and action_mask[ideal]:
        return ideal

    for act, delta in MOVE_DELTA[direction].items():
        if delta == (dx, dy) and action_mask[act]:
            return act

    for act in [ACTION_FORWARD, ACTION_BACKWARD, ACTION_LEFT, ACTION_RIGHT]:
        if action_mask[act]:
            return act

    return ACTION_STAY


# ---------------------------------------------------------------------------
# Bomb escape validation
# ---------------------------------------------------------------------------

def can_escape_blast(
    world:     WorldModel,
    pos:       Tuple[int, int],
    bomb_pos:  Optional[Tuple[int, int]] = None,
    blocked:   Optional[Set[Tuple[int, int]]] = None,
) -> bool:
    """True if agent can reach a cell outside the blast zone within BOMB_TIMER steps.

    selfbomb fix: optional `blocked` cells (live enemy bodies) are impassable —
    enemies physically block movement, so an escape route through them is a
    LIE that gets the agent killed by its own bomb. Default None = old behavior."""
    bp    = bomb_pos if bomb_pos is not None else pos
    blast = set(world.get_blast_cells(*bp))
    if not blast:
        return True
    blk = blocked or ()
    gs  = world.grid_size
    queue   = deque([(pos[0], pos[1], 0)])
    visited = {pos}
    while queue:
        cx, cy, d = queue.popleft()
        if (cx, cy) not in blast:
            return True
        if d >= BOMB_TIMER:
            continue
        for dx, dy in CARDINALS:
            nx, ny = cx + dx, cy + dy
            npos   = (nx, ny)
            if npos in visited:
                continue
            if npos in blk:
                continue
            if not world.can_step(cx, cy, nx, ny):
                continue
            visited.add(npos)
            queue.append((nx, ny, d + 1))
    return False

# ---------------------------------------------------------------------------
# Emergency escape
# ---------------------------------------------------------------------------

def safe_flee_action(
    world:       WorldModel,
    pos:         Tuple[int, int],
    direction:   int,
    action_mask: list,
) -> int:
    """
    BFS to the nearest cell NOT in any blast zone.
    Uses wall-aware blast propagation so walls between agent and bomb
    are correctly treated as protection.
    """
    danger   = world.dangerous_cells()
    gs       = world.grid_size

    candidates = sorted(
        [(abs(x - pos[0]) + abs(y - pos[1]), x, y)
         for y in range(gs) for x in range(gs)
         if (x, y) not in danger and world.is_walkable(x, y)]
    )
    goals = [(x, y) for _, x, y in candidates[:24]]

    # avoid=None intentionally: must cross danger to escape.
    # Turn-aware: a flee path that needs fewer turns reaches safety sooner.
    act = nav_step(world, pos, direction, set(goals), None, action_mask)
    if act is not None:
        return act

    for act in [ACTION_FORWARD, ACTION_BACKWARD, ACTION_LEFT, ACTION_RIGHT]:
        if action_mask[act]:
            return act
    return ACTION_STAY


def random_move(action_mask: list) -> int:
    moves = [a for a in [ACTION_FORWARD, ACTION_BACKWARD, ACTION_LEFT, ACTION_RIGHT]
             if action_mask[a]]
    return random.choice(moves) if moves else ACTION_STAY
