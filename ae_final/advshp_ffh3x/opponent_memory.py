"""
opponent_memory.py — Persistent aggregate stats across the tournament.

The contest Docker container persists across rounds; `/reset` only rebuilds
AEManager. Module-level state here survives the rebuild. We track behavior
aggregates that transfer across randomized maps in advanced mode — NOT
layouts, since those rotate per round.

What we track:
  - enemy_bomb_obs: cumulative count of unique enemy bomb sightings
  - agent_tick_count: total ticks observed
  - death_events: HP-0 transitions on us
  - returns_per_round: list of (return_this_round) if caller commits per round

Active adaptation hooks (rates derived from running totals — scale-invariant
across single-agent deployment vs multi-agent bench):
  - adaptive_topk_temp(): widen goal-sampling temperature when we're dying
    a lot. Anti-exploit hedge for repeated matchups.

Calibration: from 4-version × 20-seed analysis (analyze_versions data):
  - avg death_rate ≈ 0.009/tick (1.87 deaths / 200 ticks)
  - avg bomb_aggression ≈ 0.030/tick (~6 bombs per 200 ticks per observer)
  Thresholds are set so adaptation fires when we're DOING WORSE than
  these averages, not when conditions are merely typical.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Set, Tuple

import numpy as np

# Trigger when stats exceed these (per-tick rates).
DEATH_RATE_THRESHOLD = 0.012   # ~2.4 deaths / 200 ticks; > observed avg 0.0094
BOMB_AGGR_THRESHOLD  = 0.045   # ~9 enemy bombs / 200 ticks; > observed avg 0.030

# Min observation budget before any adaptation fires. 150 ticks ≈ 3/4 of one
# round in deployment, or quick to reach in bench (multiple agents observing).
WARMUP_TICKS = 150

# v1b86_v7 — DELIBERATE GAMBLE (LB slot, NOT the spec's safe ±25% knob).
# The spec's clamped knob is provably INERT on the v5 economy (base EV
# dominates tile EV 25–43×, so ±25% never flips a decision). To have ANY
# chance at a step-change we need a real MODE SWITCH: at low tile-contention
# (field ignores the safe income) genuinely flip into HARVEST — big tile-EV
# boost + base-EV damp — instead of trekking to far winner-take-all bases.
# This is high-variance and UNVALIDATABLE locally (mirror opponents farm
# unlike the blind field); it can regress below v5's 0.63. Accepted as a
# bet. Safety floors: (1) no adaptation before WARMUP (≈round 2) ⇒ pre-warmup
# == v5 exactly; (2) LAST_HIT (near-dead base) is EXEMPT from the damp — a
# cheap guaranteed +150 is always taken; (3) v5 assault-magnet untouched.
CONTENTION_LOW  = 0.15   # ≤ this → full HARVEST mode
CONTENTION_HIGH = 0.45   # ≥ this → full HUNT mode (== v5)
TILE_BOOST = 12.0        # tile-EV ×factor at full harvest (deliberately big)
BASE_DAMP  = 0.30        # non-LAST_HIT base-EV ×factor at full harvest


@dataclass
class MetaStats:
    enemy_bomb_obs:   int = 0
    agent_tick_count: int = 0
    death_events:     int = 0

    returns_per_round: List[float] = field(default_factory=list)

    _bombs_seen: Set[Tuple[int, int, int]] = field(default_factory=set)
    _prev_frozen: dict = field(default_factory=dict)

    # v1b86_v7: tile-contention aggregates (persist across rounds in META).
    tiles_seen_present:       int = 0
    tiles_vanished_not_by_us: int = 0
    _tiles_present_prev: Set[Tuple[int, int]] = field(default_factory=set)

    def observe_tick(self, world, agent_health: float, frozen_ticks: int,
                     observer: str = "default") -> None:
        self.agent_tick_count += 1

        # Dedupe bomb sightings by (cell, integer-timer) so repeated
        # observations of the same bomb on consecutive ticks count once.
        ys, xs = np.where(world.bomb_timer > 0)
        for y, x in zip(ys.tolist(), xs.tolist()):
            key = (int(x), int(y), int(world.bomb_timer[y, x]))
            if key not in self._bombs_seen:
                self._bombs_seen.add(key)
                self.enemy_bomb_obs += 1

        prev = self._prev_frozen.get(observer, 0)
        if prev == 0 and frozen_ticks > 0:
            self.death_events += 1
        self._prev_frozen[observer] = frozen_ticks

        # v1b86_v7: tile-contention. A tile we knew present that flipped to
        # gone on a tick we were NOT standing on it ⇒ a rival took it (or a
        # rival's blast destroyed it). note_visit() ran just before this, so
        # the last visit entry is our current cell.
        present_now = {p for p, rec in world.tiles.items()
                       if rec.step_collected < 0}
        our_pos = (world._visit_history[-1]
                   if world._visit_history else None)
        for p in self._tiles_present_prev - present_now:
            if p != our_pos:                       # not collected by us
                self.tiles_vanished_not_by_us += 1
        self.tiles_seen_present += len(present_now - self._tiles_present_prev)
        self._tiles_present_prev = present_now

        # v1b86_v7: sparse stderr probe (spec de-risk #3) — read from the
        # first LB submission whether contention is discriminative in the
        # real blind field before trusting it. ~once/round, never on /ae path.
        if self.agent_tick_count % 200 == 0:
            import sys
            print(f"[v7] tick={self.agent_tick_count} "
                  f"contention={self.contention:.3f} "
                  f"seen={self.tiles_seen_present} "
                  f"lost={self.tiles_vanished_not_by_us}",
                  file=sys.stderr, flush=True)

    def commit_round(self, total_return: float) -> None:
        """Optional: caller (ae_server /reset hook) can record per-round
        returns for further analysis. Not currently used in adaptation."""
        self.returns_per_round.append(float(total_return))

    @property
    def bomb_aggression(self) -> float:
        if self.agent_tick_count <= 0:
            return 0.0
        return self.enemy_bomb_obs / self.agent_tick_count

    @property
    def death_rate(self) -> float:
        if self.agent_tick_count <= 0:
            return 0.0
        return self.death_events / self.agent_tick_count

    @property
    def contention(self) -> float:
        """Fraction of observed-present tiles that vanished to a rival —
        a map-invariant estimate of how hard the field competes for the
        safe (low-variance) tile income. Stable by ~round 3 (persists)."""
        if self.tiles_seen_present <= 0:
            return 0.0
        return self.tiles_vanished_not_by_us / self.tiles_seen_present


META = MetaStats()


def adaptive_topk_temp(default: float = 0.3) -> float:
    """Widen goal-sampling temperature when we've been dying often or
    opponents are bomb-heavy. Either condition signals an exploitable
    pattern we want to break out of."""
    if META.agent_tick_count < WARMUP_TICKS:
        return default
    if META.death_rate > DEATH_RATE_THRESHOLD:
        return default * 1.6
    if META.bomb_aggression > BOMB_AGGR_THRESHOLD:
        return default * 1.3
    return default


def harvest_factor() -> float:
    """v1b86_v7 GAMBLE — returns h ∈ [0,1]: the strength of HARVEST mode.

      h = 1  → full HARVEST  (contention ≤ CONTENTION_LOW: field ignores
               tiles, so flip hard into farming the safe income)
      h = 0  → full HUNT     (contention ≥ CONTENTION_HIGH, OR pre-warmup):
               behaviour is EXACTLY LB-proven v5.

    Planner turns h into a big tile-EV boost + a base-EV damp (LAST_HIT
    exempt). Pre-warmup h=0 ⇒ no behavioural change until ≈round 2."""
    if META.agent_tick_count < WARMUP_TICKS:
        return 0.0
    c = META.contention
    if c <= CONTENTION_LOW:
        return 1.0
    if c >= CONTENTION_HIGH:
        return 0.0
    # linear: low contention → high harvest
    return 1.0 - (c - CONTENTION_LOW) / (CONTENTION_HIGH - CONTENTION_LOW)


