"""
rule_agent.py — Elite rule-based AE agent (718_audited).

Capabilities
------------
1.  EV-based goal scoring — every trade-off is computed, not hand-tuned.
2.  Enemy base HP awareness — alloc + LAST_HIT prefer weaker bases.
3.  Multi-target bombing with 3-horizon enemy-position prediction.
4.  Tile respawn scheduling — returns to farm the same tile every 40 steps.
5.  Symmetry-predicted enemy bases — rushes probable positions before scouting.
6.  Wall-aware blast-zone avoidance — walls between agent and bomb = protection.
7.  Alloc/swarm bomb re-routing (HP-weighted + horizon-aware).
8.  Loop-aware goal scoring (anti-thrash; base goals via approach-cell visits).

Notes
-----
The blind_mode flag (True in deployment) suppresses HUNT_AGENT and DEFEND.
The RESPAWN_CAMP code path was removed in the audit (combat.respawn_camp_shot
required frozen_ticks >= fuse=5 but env's FREEZE_TURNS=3 made it unfireable);
GoalType.RESPAWN_CAMP is preserved as a reserved enum slot for bc3 aux
supervision index compatibility, but no code path creates one.

Usage
-----
    agent = RuleAgent(grid_size=16)
    action = agent.act(obs, agent_id)

For the RL-augmented version, pass skip_world_update=True after calling
world.update() manually, so the world model is not updated twice:

    agent.world.update(obs)
    agent._current_goal = forced_goal   # inject RL goal
    agent._goal_age = 0
    action = agent.act(obs, agent_id, skip_world_update=True)
"""

from __future__ import annotations
import math
import random
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from channels import (
    ACTION_STAY, ACTION_PLACE_BOMB,
    ACTION_FORWARD, ACTION_BACKWARD,
    BLAST_RADIUS, BOMB_TIMER, AGENT_MAX_HP, BOMB_DAMAGE,
)
from world_model import WorldModel
from navigator import (
    bfs, path_to_action,
    safe_flee_action, random_move,
    nav_step, bfs_actions,
)
from combat import (
    approach_cells, multi_target_score,
)
from planner import (
    score_goals, GoalType, GoalSpec, GOAL_PERSISTENCE_TIMEOUT, ENDGAME_STEP,
)
import opponent_memory

GOAL_COMMIT_STEPS = 3   # steps before re-scoring goals
TILEFARM          = True  # new level: chain-collect tiles (tilefarm.py)
TOTAL_STEPS       = 200
OPPORTUNISTIC_BOMB_THRESHOLD = 40.0  # min multi_target_score for opportunistic bombing

# v7_v1_alloc: the STRUCTURAL generalization of bc. Diagnostic (deterministic
# faithful objective) pinned the gap as ~5-7 bombs/round landing OFF bases
# (hitBase 18.5 bad vs 25.8 good; same ~25 bombs, low whiff). bc suppressed
# ONLY the discretionary retreating-bomb (+84 tie). alloc does it for ALL
# off-base bombs via a per-tick deliverability search: if v7_v1 would place
# a bomb covering NO candidate base, and a base IS turn-aware-deliverable
# within the round budget (cost + margin <= ticks left), RE-ROUTE that bomb
# to the base instead of spending it off-base. Endgame release (>=
# ENDGAME_STEP -> never re-route, dump bombs) prevents hoarding/waste.
# Bounded: flag off / not a bomb / bomb covers a base / no deliverable base
# / endgame => byte-identical to v7_v1.
ALLOC = True
ALLOC_PLACE_MARGIN = 6   # ticks reserved to arrive + place after re-route

# v7_v1_swarm: the STRUCTURAL reframe. Verified mechanics: agents are
# IMMORTAL (freeze 3t -> respawn at the SAME cell, full HP), our own bombs
# are same-team-harmless, reward is ABSOLUTE. Bases are a finite one-time
# pool that the competitive field gang-kills early (own_base -47/round vs
# strong). The enemy swarm is an INFINITE renewable pool that, in the
# competitive regime, CLUSTERS hard on bases. v7_v1/alloc are base-rushers
# blind to it; `better` accidentally won +417 vs strong by cluster-bombing
# the rush swarm. SWARM makes that the explicit lever: each tick, if a
# bomb-cell is reachable cheaply whose blast covers >= SWARM_MIN LIVE
# (non-frozen) enemies, re-target it. Respawn-lock is emergent: the densest
# cell stays densest as the swarm respawns in-place / re-clusters, so the
# per-tick search keeps re-selecting it as bombs regenerate.
# REGIME-ADAPTIVE BY CONSTRUCTION: random opponents are spatially uniform
# -> P(>= SWARM_MIN in one r2 blast) ~ 0 -> SWARM ~never fires -> == alloc
# (no random regression, the property `better2` failed to hand-tune);
# competitive opponents gang-cluster -> fires -> harvests. The cluster
# threshold IS the regime classifier.
# Bounded: flag off / no bomb / endgame / <SWARM_MIN enemies / current
# action already a cluster-or-base bomb / no cluster cell reachable within
# SWARM_MAX_DETOUR => byte-identical to alloc.
SWARM = True
SWARM_MIN          = 3   # min LIVE enemies in one blast to call it a cluster
# v22d: SWARM_MAX_DETOUR widened from 4 to 6. The cluster threshold
# (SWARM_MIN=3) already gates fires, so wider detour just lets us go
# further for REAL clusters when found. Modest extension.
SWARM_MAX_DETOUR   = 6   # was 4 — wider divert radius for clusters
SWARM_PLACE_MARGIN = 2   # ticks reserved to arrive + place after divert
# v22d: FUSE-AWARE late-game. Bombs placed after tick 195 won't detonate
# before truncation (game ends at tick 199 — bomb placed at 195 = fires
# at 200, just past). Suppress to save the bomb in reserve (no downside).
FUSE_DEAD_TICK = 195

# v1b86_v1 #3: vs blind / fixed opponents the softmax top-K mixing is the
# anti-exploitation hedge for *repeated adaptive* matchups — against blind
# models it is pure EV loss (it deliberately picks a worse goal some % of
# the time). Greedy argmax is strictly optimal here. temp<=0 ⇒ argmax.
BLIND_MODE    = False
# v1b86_v5: co-attack bases other teams are hitting (post-hotfix every
# attacker gets full +20 dmg; only the +50 splits) — best reward-per-bomb.
ASSAULT_MAGNET = True
TOPK_SAMPLE_K = 3
TOPK_TEMP     = 0.0 if BLIND_MODE else 0.3


def _sample_top_k(goals, k: int = TOPK_SAMPLE_K, temp: Optional[float] = None):
    if temp is None:
        temp = (TOPK_TEMP if BLIND_MODE
                else opponent_memory.adaptive_topk_temp(TOPK_TEMP))
    head = goals[:k]
    if len(head) <= 1:
        return head[0] if head else goals[0]
    if temp <= 0.0:
        # greedy: goals arrive pre-sorted desc by EV
        return max(head, key=lambda g: g.ev)
    max_ev = max(g.ev for g in head)
    # ev-max normalisation prevents exp overflow on near-FLEE values.
    weights = [math.exp((g.ev - max_ev) / temp) for g in head]
    total = sum(weights)
    if total <= 0:
        return head[0]
    r = random.random() * total
    acc = 0.0
    for g, w in zip(head, weights):
        acc += w
        if r <= acc:
            return g
    return head[-1]


class RuleAgent:
    """One instance per team; persists across the entire episode."""

    def __init__(self, grid_size: int = 16):
        self.world           = WorldModel(grid_size)
        self._current_goal   : Optional[GoalSpec] = None
        self._goal_age       : int  = 0
        self._explore_goals  : List[Tuple[int, int]] = []
        self._prev_pos       : Optional[Tuple[int, int]] = None
        self._stuck_count    : int  = 0
        self._retreat_target : Optional[Tuple[int, int]] = None
        self._base_dead      : bool = False
        self._base_vengeance : bool = False   # True for remaining ticks after base dies
        # 718_audited: last observed team_bombs, exposed via the bc3 aux
        # supervision API. Stored at each act() call.
        self._last_team_bombs: int = 0
        # v33: WEAK-BASE DOUBLE-TAP state. When we drop bomb #1 at a base
        # with HP <= 40 + team_bombs >= 2, we commit to bombing #2 at an
        # overlapping approach next tick. Two bombs detonate within 1
        # tick of each other → 40 damage burst → guaranteed kill of
        # the weak base. High-max upside for the perfect-condition
        # scenario; cost = 1 extra bomb (insurance against base survival).
        self._double_tap_base: Optional[Tuple[int, int]] = None
        # osc fix: A-B-A-B shuttle detector state
        self._osc_hist: List[Tuple[int, int]] = []
        self._osc_run : int = 0


    def _enemy_blocked(self):
        """Live enemy bodies (+1-step predictions) — they block escape routes."""
        blk = set()
        for e in self.world.enemies.values():
            if e.frozen_ticks > 0:
                continue
            blk.add(e.pos)
            blk.add(e.predicted_pos(1))
        return blk

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def act(
        self,
        obs:               dict,
        agent_id:          str,
        skip_world_update: bool = False,
    ) -> int:
        """v7_v1_swarm: alloc base + cluster-bomb (immortal-swarm-harvest)
        override. Order: v7_v1 decision -> alloc base re-route -> SWARM
        cluster override. Bounded: SWARM off => identical to alloc; ALLOC
        off => identical to v7_v1."""
        a = self._act_impl(obs, agent_id, skip_world_update)
        a = self._alloc_route(a, obs)
        if SWARM:
            sw = self._swarm_decide(obs, a)
            if sw is not None:
                a = sw
        # v22d: fuse-aware suppression. Bombs placed after FUSE_DEAD_TICK
        # never detonate (game ends before fuse expires). Strictly safe.
        if a == ACTION_PLACE_BOMB and int(obs['step']) >= FUSE_DEAD_TICK:
            a = ACTION_STAY
        if a == ACTION_STAY and int(obs['step']) >= FUSE_DEAD_TICK:
            try:
                ax2=int(obs['location'][0]); ay2=int(obs['location'][1]); dr2=int(obs['direction'])
                _dz2=self.world.dangerous_cells(); t2=[t[0] for t in self.world.available_tiles() if t[0] not in _dz2]
                if t2:
                    a2=nav_step(self.world,(ax2,ay2),dr2,set(t2),self.world.dangerous_cells(),list(obs['action_mask']))
                    if a2 is not None: a=a2
            except Exception: pass
        # v33: AGENT-FACEOFF HANDLING. If our chosen action would walk
        # us INTO a cell with an enemy agent (env blocks → tick wasted),
        # convert to a more productive action:
        #   - If we have a bomb + can escape → PLACE_BOMB (covers them)
        #   - Else → STAY (no wasted collision tick)
        if a in (ACTION_FORWARD, ACTION_BACKWARD):
            from channels import MOVE_DELTA as _MD
            direction = int(obs['direction'])
            mv = _MD[direction].get(a)
            if mv is not None:
                ax = int(obs['location'][0]); ay = int(obs['location'][1])
                next_cell = (ax + mv[0], ay + mv[1])
                enemy_cells = {e.pos for e in self.world.enemies.values()}
                if next_cell in enemy_cells:
                    # Collision would happen — pick a better action
                    team_bombs = int(obs['team_bombs'])
                    mask = list(obs['action_mask'])
                    if team_bombs > 0 and mask[ACTION_PLACE_BOMB]:
                        from navigator import can_escape_blast as _can_escape
                        if _can_escape(self.world, (ax, ay), (ax, ay), blocked=self._enemy_blocked()):
                            a = ACTION_PLACE_BOMB
                        elif mask[ACTION_STAY]:
                            a = ACTION_STAY
                    elif mask[ACTION_STAY]:
                        a = ACTION_STAY
        # SEARCH LAYER (deployable safety net): short-horizon blast-escape search.
        # Overrides ONLY when v33's action is provably fatal and a valid action survives.
        try:
            from search import override as _search_override
            a = _search_override(self.world, a, obs['location'], obs['direction'],
                                 list(obs['action_mask']), hp=float(obs['health'][0]))
        except Exception:
            pass
        return a

    def _alloc_route(self, a: int, obs: dict) -> int:
        """v7_v1_alloc body: if the decision is an OFF-base PLACE_BOMB and a
        base is turn-aware-deliverable within the round budget, RE-ROUTE
        that bomb to the base. Bounded -> see ALLOC note; flag off == v7_v1."""
        if not ALLOC or a != ACTION_PLACE_BOMB:
            return a
        ax, ay = int(obs['location'][0]), int(obs['location'][1])
        step = int(obs['step']); tb = int(obs['team_bombs'])
        if step >= ENDGAME_STEP or tb <= 0:
            return a                                   # endgame: dump bombs
        cands = self.world.candidate_enemy_bases()
        if not cands:
            return a
        blast = set(self.world.get_blast_cells(ax, ay))
        if any(b in blast for b in cands):
            return a                                   # already covers a base
        direction = int(obs['direction']); mask = list(obs['action_mask'])
        danger = self.world.dangerous_cells()
        budget = 200 - step
        # 718_audited E1: rank deliverables by (cost, base_hp). The original
        # picked any cheapest cost, with dict-iteration order breaking ties
        # arbitrarily — so a 100-HP base could win a tie against a 4-HP base
        # at the same distance. This tie-break sends ties to the weaker
        # base. NOTE: this only changes behavior when two deliverables have
        # IDENTICAL cost; bases at different costs still ranked by cost
        # alone. Symmetry-predicted bases default to full HP (1.0) — they
        # correctly lose ties to confirmed weak bases.
        best_set = None
        best_key = (1 << 30, 0.0)
        for b in cands:
            hp_frac = self.world.enemy_bases.get(b, 1.0)
            ac = approach_cells(self.world, *b) or [b]
            act_, cost = bfs_actions(self.world, (ax, ay), direction,
                                     set(ac), avoid=danger)
            if act_ is None:
                continue
            if cost + ALLOC_PLACE_MARGIN > budget:
                continue
            key = (cost, hp_frac)        # lower cost wins; tie → lower hp
            if key < best_key:
                best_key, best_set = key, set(ac)
        if best_set is None:
            return a                                   # no base deliverable
        mv = nav_step(self.world, (ax, ay), direction, best_set,
                      danger, mask)
        if mv is not None and mv != ACTION_PLACE_BOMB:
            return mv                                  # re-route to the base
        return a

    def _swarm_decide(self, obs: dict, a: int) -> Optional[int]:
        """Immortal-swarm cluster-harvest. Returns an action that re-targets
        the densest reachable enemy cluster, or None to defer to alloc.

        Fires ONLY when a bomb-cell reachable within SWARM_MAX_DETOUR covers
        >= SWARM_MIN LIVE (non-frozen) enemies. Frozen enemies respawn at the
        SAME cell, so the densest cell persists -> the per-tick re-selection
        IS the respawn-lock; no explicit state needed. The cluster threshold
        is the intrinsic regime classifier (see SWARM note)."""
        tb = int(obs['team_bombs'])
        if tb <= 0:
            return None
        step = int(obs['step'])
        if step >= ENDGAME_STEP:
            return None                                # endgame dump owns it
        mask = list(obs['action_mask'])
        ax, ay = int(obs['location'][0]), int(obs['location'][1])
        direction = int(obs['direction'])
        pos = (ax, ay)
        enemies = self.world.enemies
        live_enemies = [e for e in enemies.values() if e.frozen_ticks == 0]
        live = [e.pos for e in live_enemies]
        if len(live) < SWARM_MIN:
            return None                                # too few live enemies
        danger = self.world.dangerous_cells()

        # 718_audited E2: count enemies whose current OR 1-step OR fuse-step
        # predicted position falls in the blast. Old version used CURRENT
        # position only, despite the bomb detonating BOMB_TIMER ticks later.
        # multi_target_score already does this 3-horizon dedupe (combat.py).
        # Dedupe per-enemy (one enemy counted once even if multiple horizons
        # land in blast).
        def cluster_at(cx: int, cy: int) -> Tuple[int, int]:
            bl = set(self.world.get_blast_cells(cx, cy))
            nl = 0
            for e in live_enemies:
                for h in (0, 1, 2, 3, BOMB_TIMER):  # ffd_h3
                    p = e.pos if h == 0 else e.predicted_pos(h)
                    if p in bl:
                        nl += 1
                        break
            nf = sum(1 for e in enemies.values()
                     if e.frozen_ticks > 0 and e.pos in bl)
            return nl, nf

        # Defer to alloc/base if the current action already a bomb that
        # captures a real cluster or a candidate base (alloc validated).
        if a == ACTION_PLACE_BOMB and mask[ACTION_PLACE_BOMB]:
            nl_here, _ = cluster_at(ax, ay)
            if nl_here >= SWARM_MIN:
                return None
            cb = set(self.world.get_blast_cells(ax, ay))
            if any(b in cb for b in self.world.candidate_enemy_bases()):
                return None

        budget = 200 - step
        cand_cells = {pos}
        for (ex, ey) in live:
            for dx in range(-BLAST_RADIUS, BLAST_RADIUS + 1):
                for dy in range(-BLAST_RADIUS, BLAST_RADIUS + 1):
                    cx, cy = ex + dx, ey + dy
                    if (self.world.is_walkable(cx, cy)
                            and (cx, cy) not in danger):
                        cand_cells.add((cx, cy))

        best_key = None
        best_cell = None
        for cell in cand_cells:
            nl, nf = cluster_at(*cell)
            if nl < SWARM_MIN:
                continue
            if cell == pos:
                cost = 0
            else:
                acts, cost = bfs_actions(self.world, pos, direction,
                                         {cell}, avoid=danger)
                if acts is None or cost > SWARM_MAX_DETOUR:
                    continue
                if cost + SWARM_PLACE_MARGIN > budget:
                    continue
            key = (nl, nf, -cost)
            if best_key is None or key > best_key:
                best_key, best_cell = key, cell

        if best_cell is None:
            return None
        if best_cell == pos:
            if mask[ACTION_PLACE_BOMB]:
                return ACTION_PLACE_BOMB
            return None
        mv = nav_step(self.world, pos, direction, {best_cell},
                      danger, mask)
        if mv is not None and mv != ACTION_PLACE_BOMB:
            return mv
        return None

    def _act_impl(
        self,
        obs:               dict,
        agent_id:          str,
        skip_world_update: bool = False,
    ) -> int:
        """
        Compute and return the next action.

        skip_world_update=True: world.update(obs) was already called externally
        (e.g. by the RL wrapper).  Skipping avoids a redundant update.
        """
        if not skip_world_update:
            self.world.update(obs)

        direction     = int(obs['direction'])
        ax, ay        = int(obs['location'][0]),    int(obs['location'][1])
        bx, by        = int(obs['base_location'][0]), int(obs['base_location'][1])
        base_health   = float(obs['base_health'][0])
        agent_health  = float(obs['health'][0])
        team_bombs    = int(obs['team_bombs'])
        team_resources= float(obs['team_resources'][0])
        action_mask   = list(obs['action_mask'])
        pos           = (ax, ay)
        step          = self.world.step
        self._last_team_bombs = team_bombs    # for bc3 aux supervision getter
        self.world.note_visit(pos)
        opponent_memory.META.observe_tick(
            self.world, agent_health, int(obs['frozen_ticks']), observer=agent_id,
        )

        # ---- Vengeance mode: once base dies, stay dead for rest of episode ----
        if base_health <= 0:
            self._base_dead = True
            self._base_vengeance = True

        # ---- Tile collection bookkeeping ----
        if (self._current_goal and
                self._current_goal.goal_type == GoalType.COLLECT_TILE and
                pos == self._current_goal.target):
            self.world.mark_tile_collected(pos)

        # ---- Clear retreat target when reached ----
        if self._retreat_target and pos == self._retreat_target:
            self._retreat_target = None

        # ---- Stuck detection ----
        if self._prev_pos == pos:
            self._stuck_count += 1
        else:
            self._stuck_count = 0
        self._prev_pos = pos
        if self._stuck_count >= 4:
            self._current_goal = None
            self._goal_age     = 0
            self._stuck_count  = 0

        # ================================================================
        # IMMEDIATE OVERRIDE: flee if in blast zone
        # ================================================================
        danger = self.world.dangerous_cells()
        if pos in danger:
            # v1b86 AUDIT FIX: unconditional FLEE left big reward on the
            # table. If a bomb HERE finishes a near-dead enemy base, the
            # reward (+50 destroy +~20 damage) dwarfs the incoming hit
            # (≤ -BOMB_DAMAGE = -20). Take the kill, then flee next tick.
            if team_bombs > 0 and action_mask[ACTION_PLACE_BOMB]:
                blast_now = set(self.world.get_blast_cells(ax, ay))
                for bp, hpf in self.world.enemy_bases.items():
                    if bp in blast_now and hpf * 100.0 <= BOMB_DAMAGE:
                        return ACTION_PLACE_BOMB

            # Retreating bomb: if an enemy pursuer is in our blast LOS, drop
            # a bomb at current position before fleeing — bomb actually hits
            # them (deals 20 damage / +15 kill if near-dead).
            # 718_audited correctness: original used Manhattan <= 2, but our
            # blast is Chebyshev + LOS — an enemy at Manh 2 with a wall
            # between is NOT in our blast. Now we use the actual blast set
            # so the bomb only fires when it can land damage.
            if team_bombs > 0 and action_mask[ACTION_PLACE_BOMB]:
                blast_now = set(self.world.get_blast_cells(ax, ay))
                for enemy in self.world.enemies.values():
                    if enemy.pos in blast_now:
                        return ACTION_PLACE_BOMB
            if (self._retreat_target and
                    self._retreat_target not in danger and
                    self._current_goal and
                    self._current_goal.target):
                a = nav_step(self.world, pos, direction,
                             self._retreat_target, None, action_mask)
                if a is not None:
                    return a
            return safe_flee_action(self.world, pos, direction, action_mask)

        # osc fix: the same-cell stuck detector is BLIND to A-B-A-B two-cell
        # shuttles (position alternates every tick, resetting it). Detect a
        # sustained 2-cycle and break it: drop the goal and take one
        # randomized step so the flip-flop symmetry is broken.
        self._osc_hist.append(pos)
        if len(self._osc_hist) > 6:
            self._osc_hist.pop(0)
        _oh = self._osc_hist
        if (len(_oh) >= 4 and _oh[-1] == _oh[-3] and _oh[-2] == _oh[-4]
                and _oh[-1] != _oh[-2]):
            self._osc_run += 1
        else:
            self._osc_run = 0
        if self._osc_run >= 6:
            self._osc_run = 0
            self._osc_hist = []
            self._current_goal = None
            self._goal_age = 0
            return random_move(action_mask)

        # ================================================================
        # v33: WEAK-BASE DOUBLE-TAP execution. If we armed _double_tap_base
        # last tick (bomb #1 dropped at weak base, ≥2 bombs available),
        # try to place bomb #2 NOW at an overlapping approach cell.
        # Two bombs detonating within 1 tick → 40 damage burst → kill
        # the weak base for sure.
        # ================================================================
        if (self._double_tap_base is not None
                and team_bombs > 0
                and action_mask[ACTION_PLACE_BOMB]
                and self._double_tap_base in self.world.enemy_bases):
            target_base = self._double_tap_base
            blast_now = set(self.world.get_blast_cells(ax, ay))
            self._double_tap_base = None   # consume flag regardless
            if target_base in blast_now:
                # Our current cell still covers the target — fire!
                from navigator import can_escape_blast as _can_escape
                if _can_escape(self.world, pos, pos, blocked=self._enemy_blocked()):
                    return ACTION_PLACE_BOMB

        # ================================================================
        # LAST STAND: when critically low HP, bomb kamikaze if in range.
        # 718_audited: bomb_would_hit_ally_base always False, removed.
        # ================================================================
        if (agent_health <= BOMB_DAMAGE and team_bombs > 0
                and action_mask[ACTION_PLACE_BOMB]):
            blast_set = set(self.world.get_blast_cells(ax, ay))
            for enemy in self.world.enemies.values():
                if enemy.pos in blast_set:
                    return ACTION_PLACE_BOMB
            for base_pos in self.world.enemy_bases:
                if base_pos in blast_set:
                    return ACTION_PLACE_BOMB

        # ================================================================
        # v17 (v14): SPAWN-CAMP on FRESH FREEZE.
        # When enemy with frozen_ticks==3 in our blast, drop bomb. Detonates
        # 5 ticks later = 2 ticks after respawn. They can move ≤2 cells,
        # BLAST_RADIUS=2 covers them → guaranteed +20 damage.
        # ================================================================
        if (team_bombs > 0 and action_mask[ACTION_PLACE_BOMB]
                and pos not in danger):
            blast_now = set(self.world.get_blast_cells(ax, ay))
            for enemy in self.world.enemies.values():
                if (enemy.frozen_ticks == 3
                        and enemy.pos in blast_now):
                    from navigator import can_escape_blast as _can_escape
                    if _can_escape(self.world, pos, pos, blocked=self._enemy_blocked()):
                        return ACTION_PLACE_BOMB

        # ================================================================
        # v20: BLIND-BOT HARVESTER — the CORE FIX.
        # Against blind/random LB opponents who don't dodge, a single enemy
        # in our blast is worth +20 damage (and possibly +15 kill if
        # they're already low-HP). Currently OPPORTUNISTIC_BOMB_THRESHOLD=40
        # blocks this — a single-enemy blast scores 20, fails the gate.
        # We MISS every solo-enemy opportunity. Against blind bots, that's
        # the LARGEST untapped reward stream — they walk into our blast
        # randomly all game.
        # Gate: any NON-FROZEN enemy in current blast (including h=1/h=fuse
        # predicted positions), have a bomb, can escape. Fire.
        # Bounded: only fires when an enemy IS in the blast — never a
        # waste-shot. Won't fire when pos in danger (safety override above).
        # ================================================================
        if (team_bombs > 0 and action_mask[ACTION_PLACE_BOMB]
                and pos not in danger):
            blast_now = set(self.world.get_blast_cells(ax, ay))
            for enemy in self.world.enemies.values():
                if enemy.frozen_ticks > 0:
                    continue  # frozen enemies skipped (already handled above)
                # Check enemy presence at h=0, h=1, h=BOMB_TIMER (matches
                # the same horizon set used by multi_target_score).
                hit = False
                for h in (0, 1, 2, 3, BOMB_TIMER):  # ffd_h3
                    ep = enemy.pos if h == 0 else enemy.predicted_pos(h)
                    if ep in blast_now:
                        hit = True
                        break
                if hit:
                    from navigator import can_escape_blast as _can_escape
                    if _can_escape(self.world, pos, pos, blocked=self._enemy_blocked()):
                        return ACTION_PLACE_BOMB

        # 718_audited: RESPAWN_CAMP wait phase removed (the entire goal type
        # was mathematically unfireable, see audit).

        # ================================================================
        # Persistence timeout: force re-evaluate if stuck on same base attack
        # ================================================================
        if (self._current_goal and
                self._current_goal.goal_type in (GoalType.LAST_HIT_BASE, GoalType.HUNT_BASE, GoalType.HUNT_AGENT) and
                self._goal_age >= GOAL_PERSISTENCE_TIMEOUT):
            self._current_goal = None
            self._goal_age     = 0

        # ================================================================
        # v1b86_v1 #7: ENDGAME ALL-IN. Past ENDGAME_STEP, a bomb still in
        # the bank at truncation scores zero. Dump everything at bases —
        # bomb if any base is in our blast now, else beeline (turn-aware,
        # ignoring danger: own bombs are harmless, an enemy hit is cheap
        # vs a wasted bomb) to the nearest base's approach cells.
        # ================================================================
        if step >= ENDGAME_STEP and team_bombs > 0:
            if action_mask[ACTION_PLACE_BOMB]:
                blast_now = set(self.world.get_blast_cells(ax, ay))
                if any(bp in blast_now for bp in self.world.enemy_bases):
                    return ACTION_PLACE_BOMB
            approach: list = []
            for bp in self.world.enemy_bases:
                approach.extend(approach_cells(self.world, *bp))
            if not approach:
                approach = [p for p in self.world.candidate_enemy_bases()
                            if p not in self.world.enemy_bases]
            if approach:
                a = nav_step(self.world, pos, direction,
                             set(approach), None, action_mask)
                if a is not None:
                    return a

        # ================================================================
        # Goal selection (re-score every GOAL_COMMIT_STEPS steps)
        # ================================================================
        self._goal_age += 1
        if self._goal_age >= GOAL_COMMIT_STEPS or self._current_goal is None:
            goals = score_goals(
                world=self.world, agent_pos=pos,
                team_bombs=team_bombs, team_resources=team_resources,
                base_health=base_health, agent_health=agent_health,
                action_mask=action_mask, step=step, total_steps=TOTAL_STEPS,
                current_goal=self._current_goal,
                agent_id=agent_id,
                agent_dir=direction, blind_mode=BLIND_MODE,
                assault_magnet=ASSAULT_MAGNET,
            )
            best = _sample_top_k(goals)

            # v1b86_v1 #5: finish discipline. Spreading bombs thinly across
            # bases loses every +50 destroy bonus (5 bombs on 1 base = 150;
            # 1 each on 5 = 100). Once committed to a CONFIRMED base, stay on
            # it until it's destroyed unless we must FLEE or another base is
            # *dramatically* better — even with 0 bombs in hand (we loiter /
            # farm nearby resources, see _exec_base_attack, rather than
            # abandoning it and walking all the way back later).
            cg = self._current_goal
            committed = (
                cg is not None
                and cg.goal_type in (GoalType.LAST_HIT_BASE, GoalType.HUNT_BASE)
                and cg.target in self.world.enemy_bases
            )
            if committed:
                # 718_audited bug fix: original used cg.ev (the STALE EV from
                # when we committed). If our committed base has degraded
                # since then (HP dropped via others' bombs), the stale value
                # is wrong and we'd over-commit. Look up the FRESH EV from
                # the just-scored goals list for cg.target instead.
                fresh_cg_ev = next(
                    (g.ev for g in goals
                     if g.target == cg.target and g.goal_type in
                     (GoalType.LAST_HIT_BASE, GoalType.HUNT_BASE)),
                    None,
                )
                if fresh_cg_ev is None:
                    # Target no longer scorable — committed bag is gone.
                    keep = False
                else:
                    keep = (
                        best.goal_type != GoalType.FLEE
                        and not (best.target != cg.target
                                 and best.ev > fresh_cg_ev * 1.5)
                    )
                if keep:
                    self._goal_age = 0   # refresh commitment, retain target
                else:
                    self._current_goal = best
                    self._goal_age     = 0
            else:
                self._current_goal = best
                self._goal_age     = 0

            # Clear retreat target when switching to non-base-attack goal
            if self._current_goal.goal_type not in (GoalType.LAST_HIT_BASE, GoalType.HUNT_BASE, GoalType.HUNT_AGENT):
                self._retreat_target = None

        goal = self._current_goal

        # TILEFARM LEVEL (new): when farming tiles, re-pick the target to start
        # the most efficient collection chain (2-tile lookahead). Only touches
        # COLLECT_TILE goals -> never affects base-rush/flee/bomb. See tilefarm.py.
        if TILEFARM and goal is not None and goal.goal_type == GoalType.COLLECT_TILE and goal.target is not None:
            try:
                import tilefarm
                _bt = tilefarm.better_tile(self.world, pos, direction, danger, goal.target,
                                           team_bombs=int(self._last_team_bombs))
                if _bt is not None:
                    goal.target = _bt
            except Exception:
                pass

        # ================================================================
        # Execute goal
        # ================================================================

        if goal.goal_type == GoalType.FLEE:
            return safe_flee_action(self.world, pos, direction, action_mask)

        # 718_audited: RESPAWN_CAMP dispatch removed; the enum entry is
        # kept as a reserved slot (preserves bc3 goal-index supervision) but
        # no code path creates such a goal.

        if goal.goal_type == GoalType.HUNT_AGENT:
            return self._exec_hunt_agent(goal, pos, direction, action_mask, team_bombs, danger)

        if goal.goal_type in (GoalType.LAST_HIT_BASE, GoalType.HUNT_BASE):
            return self._exec_base_attack(
                goal, pos, direction, action_mask, team_bombs, danger
            )

        if goal.goal_type == GoalType.COLLECT_TILE and goal.target:
            a = nav_step(self.world, pos, direction, goal.target,
                         danger, action_mask)
            if a is not None:
                return a

        if goal.goal_type == GoalType.DEFEND:
            return self._exec_defend(goal, pos, direction, action_mask, team_bombs, danger)

        if goal.goal_type == GoalType.EXPLORE:
            return self._exec_explore(pos, direction, action_mask, danger)

        return random_move(action_mask)

    # ------------------------------------------------------------------
    # Goal executors
    # ------------------------------------------------------------------

    def _exec_base_attack(
        self, goal: GoalSpec, pos: Tuple[int, int],
        direction: int, action_mask: list,
        team_bombs: int, danger: set,
    ) -> int:
        if goal.target is None:
            return random_move(action_mask)

        # Opportunistic bombing: if current position has high multi-target
        # value that hits at least one base, bomb immediately.  The retreat
        # target is set relative to the HIT base so follow-up is possible.
        if team_bombs > 0 and action_mask[ACTION_PLACE_BOMB]:
            score = multi_target_score(self.world, *pos, pos, base_dead=self._base_vengeance)
            if score >= OPPORTUNISTIC_BOMB_THRESHOLD:
                blast = set(self.world.get_blast_cells(*pos))
                # 718_audited: bomb_would_hit_ally_base always False + _can_
                # safely_bomb no-op. Conditions collapsed.
                hit_base = None
                for bp in self.world.enemy_bases:
                    if bp in blast:
                        hit_base = bp
                        break
                if hit_base is not None:
                    hit_cells = approach_cells(self.world, *hit_base)
                    # v17 (v11): retreat target also avoids enemy bombs.
                    enemy_danger = self.world.dangerous_cells()
                    safe_cells = [c for c in hit_cells
                                 if c != pos and c not in blast
                                 and c not in enemy_danger
                                 and self.world.is_walkable(*c)]
                    if safe_cells:
                        self._retreat_target = max(
                            safe_cells,
                            key=lambda c: multi_target_score(self.world, *c, pos, base_dead=self._base_vengeance),
                        )
                    # v33: WEAK-BASE DOUBLE-TAP arming. If base is dying
                    # (HP <= 40) AND we have a second bomb available,
                    # arm the double-tap: next tick we'll attempt bomb #2
                    # at an overlapping approach cell. Total burst = 40
                    # damage in 2 ticks → guaranteed kill if HP <= 40.
                    hp_frac_now = self.world.enemy_bases.get(hit_base, 0.0)
                    if (hp_frac_now * 100.0 <= 40.0
                            and team_bombs >= 2):
                        self._double_tap_base = hit_base
                    return ACTION_PLACE_BOMB

        cells = approach_cells(self.world, *goal.target)

        # 718_innov Feature 1: multi-tile bomb-starved harvester.
        # Original only farmed VC_RESOURCE when bomb-starved at a base.
        # Now: while waiting for bomb regen, harvest ANY available tile
        # (mission/recon/resource), prioritised by reward value. This
        # converts dead-time at approach cells into reward.
        # v1b86_v1 #5: bomb-starved but committed to a real base — don't
        # wander off and trek all the way back. Farm the nearest tile
        # (fastest route to next reward); failing that, hold on a reachable
        # approach cell so we strike the instant a bomb regenerates.
        if team_bombs == 0 and goal.target in self.world.enemy_bases:
            # Collect all available tiles; sort by reward desc (mission > resource > recon)
            tiles_sorted = sorted(
                self.world.available_tiles(),
                key=lambda t: -t[2],   # t = (pos, channel, reward)
            )
            tile_positions = [t[0] for t in tiles_sorted]
            if tile_positions:
                # Try highest-reward tiles first (up to 5 candidates)
                for tile_pos in tile_positions[:5]:
                    a = nav_step(self.world, pos, direction, tile_pos,
                                 danger, action_mask)
                    if a is not None:
                        return a
                # Fallback: any reachable tile
                a = nav_step(self.world, pos, direction, set(tile_positions),
                             danger, action_mask)
                if a is not None:
                    return a
            if cells:
                if pos in set(cells):
                    return ACTION_STAY
                a = nav_step(self.world, pos, direction, set(cells),
                             danger, action_mask)
                if a is not None:
                    return a

        if not cells:
            if goal.target in self.world.enemy_bases:
                # Confirmed base but no approach cells — try to clear walls
                clear_action = self._try_clear_wall(
                    pos, goal.target, direction, action_mask, team_bombs, danger,
                )
                if clear_action is not None:
                    return clear_action
            # Target not confirmed or wall not found — navigate toward it directly
            a = nav_step(self.world, pos, direction, goal.target,
                         danger, action_mask)
            if a is not None:
                return a
            return random_move(action_mask)

        if pos in set(cells):
            # Already in range — bomb if possible.
            # 718_audited: removed bomb_would_hit_ally_base + _can_safely_bomb.
            if team_bombs > 0 and action_mask[ACTION_PLACE_BOMB]:
                blast = set(self.world.get_blast_cells(*pos))
                if goal.target in blast:
                    # v17 (v11): retreat avoids enemy bomb danger.
                    enemy_danger = self.world.dangerous_cells()
                    safe_cells = [c for c in cells
                                 if c != pos and c not in blast
                                 and c not in enemy_danger
                                 and self.world.is_walkable(*c)]
                    if safe_cells:
                        self._retreat_target = max(
                            safe_cells,
                            key=lambda c: multi_target_score(self.world, *c, pos, base_dead=self._base_vengeance),
                        )
                    return ACTION_PLACE_BOMB
            # Can't bomb right now — hold position so next tick we can
            return ACTION_STAY

        # Navigate to best approach cell (highest multi_target_score reachable)
        scored = sorted(
            cells, key=lambda c: multi_target_score(self.world, *c, pos, base_dead=self._base_vengeance), reverse=True,
        )
        # v16: route reward-aware — bfs treats currently-available tiles
        # as low-cost (1) vs 2 for empty cells, so paths to bases naturally
        # pick up tiles on the way. Excludes the goal cell itself from the
        # reward set (we already collect that by reaching it). Safety
        # unaffected -- avoid set unchanged.
        reward_cells = set(p for (p, _, _) in self.world.available_tiles())
        for cell in scored[:3]:
            a = nav_step(self.world, pos, direction, cell, danger, action_mask,
                         reward_cells=reward_cells)
            if a is not None:
                return a

        # Fallback to nearest reachable approach cell (turn-aware)
        a = nav_step(self.world, pos, direction, set(cells), danger, action_mask,
                     reward_cells=reward_cells)
        # v17 (v13): PROACTIVE WALL-BUST on long-path scenarios.
        if (team_bombs >= 2 and action_mask[ACTION_PLACE_BOMB] and cells):
            from navigator import bfs_to_any_distance, can_escape_blast
            nav_dist = bfs_to_any_distance(self.world, pos, list(cells),
                                           avoid=danger)
            if nav_dist >= 12:
                my_blast = set(self.world.get_blast_cells(*pos))
                wall_on_line = False
                for edge in self.world.dest_edges:
                    ca, cb = list(edge)
                    if ca in my_blast or cb in my_blast:
                        tx, ty = goal.target
                        for c in (ca, cb):
                            if (min(pos[0], tx) <= c[0] <= max(pos[0], tx) and
                                    min(pos[1], ty) <= c[1] <= max(pos[1], ty)):
                                wall_on_line = True
                                break
                        if wall_on_line:
                            break
                if wall_on_line and can_escape_blast(self.world, pos, pos, blocked=self._enemy_blocked()):
                    return ACTION_PLACE_BOMB

        if a is not None:
            return a

        # All approach cells unreachable — try clearing a wall blocking the base
        clear_action = self._try_clear_wall(
            pos, goal.target, direction, action_mask, team_bombs, danger,
        )
        if clear_action is not None:
            return clear_action

        return random_move(action_mask)

    def _try_clear_wall(
        self, pos: Tuple[int, int], target: Tuple[int, int],
        direction: int, action_mask: list,
        team_bombs: int, danger: set,
    ) -> Optional[int]:
        """When target is blocked by destructible walls, bomb to clear them.

        718_audited correctness: original iterated bomb cells via Chebyshev
        box around the wall MIDPOINT with int(round(mx+dx)). Two problems:
        (1) midpoints of horizontal walls are at half-integer x, and Python
        round uses banker's rounding (round(3.5)=4, round(4.5)=4) causing
        the dx scan [-2..2] to collapse to ~3 unique x values instead of 5.
        (2) The candidate bomb position was accepted on Chebyshev proximity
        ONLY — no LOS check. A wall behind ANOTHER wall would be picked
        but the bomb's blast wouldn't actually reach it. Now: iterate over
        integer cells around each adjacent cell of the wall, and verify
        the blast LOS actually reaches one of the wall's adjacent cells.
        """
        gs = self.world.grid_size
        best_cell = None
        best_dist = 999

        for edge in self.world.dest_edges:
            ca, cb = list(edge)
            # Skip walls far from target
            ca_d = abs(ca[0] - target[0]) + abs(ca[1] - target[1])
            cb_d = abs(cb[0] - target[0]) + abs(cb[1] - target[1])
            if min(ca_d, cb_d) > 5:
                continue

            # Try bomb positions within BLAST_RADIUS of either wall-adjacent cell
            seen_pos: Set[Tuple[int, int]] = set()
            for wall_side in (ca, cb):
                wx, wy = wall_side
                for dx in range(-BLAST_RADIUS, BLAST_RADIUS + 1):
                    for dy in range(-BLAST_RADIUS, BLAST_RADIUS + 1):
                        bx, by = wx + dx, wy + dy
                        if (bx, by) in seen_pos:
                            continue
                        seen_pos.add((bx, by))
                        if not (0 <= bx < gs and 0 <= by < gs):
                            continue
                        if not self.world.is_walkable(bx, by) or (bx, by) in danger:
                            continue
                        # LOS check: bomb's blast must actually reach the wall.
                        blast = set(self.world.get_blast_cells(bx, by))
                        if ca not in blast and cb not in blast:
                            continue
                        dist = abs(bx - target[0]) + abs(by - target[1])
                        if dist < best_dist:
                            best_cell = (bx, by)
                            best_dist = dist

        if best_cell is None:
            return None
        if pos == best_cell:
            if team_bombs > 0 and action_mask[ACTION_PLACE_BOMB]:
                return ACTION_PLACE_BOMB
            return ACTION_STAY
        a = nav_step(self.world, pos, direction, best_cell, danger, action_mask)
        if a is not None:
            return a
        return None

    # 718_audited: _exec_respawn_camp removed; no code path produces a
    # RESPAWN_CAMP goal so the executor is unreachable.

    def _exec_hunt_agent(
        self, goal: GoalSpec, pos: Tuple[int, int],
        direction: int, action_mask: list,
        team_bombs: int, danger: set,
    ) -> int:
        """Pursue and bomb a nearby low-HP enemy agent."""
        if goal.target is None:
            return random_move(action_mask)

        # Refresh target from live enemy position
        target = goal.target
        if goal.payload and goal.payload in self.world.enemies:
            enemy = self.world.enemies[goal.payload]
            hp = enemy.hp * AGENT_MAX_HP
            if hp > BOMB_DAMAGE:
                # No longer at kill range — give up
                self._current_goal = None
                self._goal_age = 0
                return random_move(action_mask)
            target = enemy.pos

        # v15: explicit wall-aware blast LOS check (was Manhattan-radius,
        # which falsely allowed bombing when a wall blocked the blast).
        # `world.get_blast_cells` already accounts for blast-LOS walls.
        # 718_audited: bomb_would_hit_ally_base + _can_safely_bomb removed.
        blast_now = set(self.world.get_blast_cells(*pos))
        if target in blast_now:
            if team_bombs > 0 and action_mask[ACTION_PLACE_BOMB]:
                return ACTION_PLACE_BOMB
            return ACTION_STAY

        # Navigate toward enemy
        path = bfs(self.world, pos, target, avoid=danger)
        if path and len(path) > 1:
            return path_to_action(path, direction, action_mask)
        return random_move(action_mask)

    def _exec_defend(
        self, goal: GoalSpec, pos: Tuple[int, int],
        direction: int, action_mask: list,
        team_bombs: int, danger: set,
    ) -> int:
        # Bomb interception. 718_audited: bomb_would_hit_ally_base +
        # _can_safely_bomb removed.
        if goal.bomb_pos and team_bombs > 0:
            if pos == goal.bomb_pos:
                if action_mask[ACTION_PLACE_BOMB]:
                    return ACTION_PLACE_BOMB
            else:
                path = bfs(self.world, pos, goal.bomb_pos, avoid=danger)
                if path and len(path) > 1:
                    return path_to_action(path, direction, action_mask)

        # Fall back to returning to base
        if goal.target:
            path = bfs(self.world, pos, goal.target, avoid=danger)
            if path and len(path) > 1:
                return path_to_action(path, direction, action_mask)

        return random_move(action_mask)

    def _exec_explore(
        self, pos: Tuple[int, int],
        direction: int, action_mask: list, danger: set,
    ) -> int:
        # Prioritise symmetry-predicted enemy bases first
        candidates = [p for p in self.world.candidate_enemy_bases()
                      if p not in self.world.enemy_bases]

        frontier   = self.world.unexplored_frontier()
        frontier.sort(key=lambda p: abs(p[0]-pos[0]) + abs(p[1]-pos[1]))

        targets = candidates[:3] + frontier[:5]
        if not targets:
            return random_move(action_mask)

        a = nav_step(self.world, pos, direction, set(targets),
                     danger, action_mask)
        if a is not None:
            return a
        return random_move(action_mask)

    # ------------------------------------------------------------------
    # RL auxiliary-supervision API (used by trial/train_rl/bc3 pipeline).
    # Typical call order each step:
    #   rule_agent.world.update(obs)
    #   action = rule_agent.act(obs, agent_id, skip_world_update=True)
    #   goal_idx    = rule_agent.get_current_goal_index()
    #   danger_grid = rule_agent.get_danger_grid()
    #   enemy_dist  = rule_agent.get_nearest_enemy_base_dist_normalised(obs['location'])
    # ------------------------------------------------------------------

    def get_current_goal_index(self) -> int:
        if self._current_goal is None:
            return int(GoalType.RANDOM) - 1
        return int(self._current_goal.goal_type) - 1

    def get_danger_grid(self, grid_size: int = 16) -> np.ndarray:
        grid = np.zeros((grid_size, grid_size), dtype=np.float32)
        for (cx, cy) in self.world.dangerous_cells():
            if 0 <= cy < grid_size and 0 <= cx < grid_size:
                grid[cy, cx] = 1.0
        return grid

    def get_nearest_enemy_base_dist_normalised(
        self, loc: Tuple[int, int], max_dist: float = 30.0
    ) -> float:
        ax = int(loc[0])
        ay = int(loc[1])
        if not self.world.enemy_bases:
            return 1.0
        min_dist = min(
            abs(bx - ax) + abs(by - ay)
            for (bx, by) in self.world.enemy_bases
        )
        return float(min(1.0, min_dist / max_dist))

    # ------------------------------------------------------------------
    # bc3-style aux supervision EXTRAS (added 2026-05-27 for aux-BC retrain)
    # ------------------------------------------------------------------
    def get_target_xy_normalised(self, grid_size: int = 16) -> np.ndarray:
        """Return (x_norm, y_norm) of current goal's target cell in [0,1]^2.
        Returns (-1.0, -1.0) if no goal or goal has no target.
        Use case: spatial supervision of WHERE the rule is heading."""
        if (self._current_goal is None or
                getattr(self._current_goal, "target", None) is None):
            return np.array([-1.0, -1.0], dtype=np.float32)
        tx, ty = self._current_goal.target
        gs = max(1, grid_size - 1)
        return np.array(
            [float(tx) / gs, float(ty) / gs], dtype=np.float32
        )

    def get_goal_age_normalised(self, max_age: float = 30.0) -> float:
        """Return current goal age (tick count of commitment) normalised to [0,1].
        Encodes the rule's COMMITMENT persistence — a hard concept for BC to
        learn from one-step (obs, action) pairs."""
        return float(min(1.0, max(0.0, self._goal_age / max_age)))

    def get_own_bomb_count_normalised(self, max_bombs: float = 3.0) -> float:
        """Return number of bombs our TEAM currently has available to place,
        normalised to [0,1]. Encodes the bomb-economy state — different
        decisions are appropriate at 0 vs 3 available bombs.

        718_audited fix: old version read world.bomb_timer which only tracks
        VISIBLE ENEMY bombs (not own); name was misleading and supervision
        signal was wrong for bc3 retrain. Now reads team_bombs from the
        most recent obs (cached in _last_team_bombs via _act_impl)."""
        return float(min(1.0, self._last_team_bombs / max_bombs))


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_agents(env) -> Dict[str, RuleAgent]:
    gs = getattr(getattr(env, 'env_config', None), 'grid_size', 16)
    return {aid: RuleAgent(grid_size=gs) for aid in env.possible_agents}
