"""
world_model.py — Persistent map + intelligence layer built from viewcone observations.

Features
--------
  • Edge-based structural / destructible wall tracking (correct for this env)
  • Enemy base HP tracking
  • Tile respawn scheduling
  • Enemy position history with 1-step velocity extrapolation
  • Threat scoring for our own base
  • Wall-aware Chebyshev blast-cell computation
  • Symmetry-predicted enemy base locations for early-game rushing
"""

from __future__ import annotations
import numpy as np
from collections import deque
from typing import Deque, Dict, List, Optional, Set, Tuple

from channels import (
    VC_VISIBLE,
    VC_WALL_E, VC_WALL_S, VC_WALL_W, VC_WALL_N,
    VC_DWALL_E, VC_DWALL_S, VC_DWALL_W, VC_DWALL_N,
    WALL_CHANNEL_DELTAS, DWALL_CHANNEL_DELTAS,
    VC_MISSION, VC_RECON, VC_RESOURCE,
    VC_ALLY_AGENT, VC_ENEMY_AGENT, VC_ALLY_BASE, VC_ENEMY_BASE,
    VC_ALLY_BOMB, VC_ENEMY_BOMB, VC_ALLY_BOMB_TIMER, VC_ENEMY_BOMB_TIMER,
    VC_ENEMY_AGENT_HP, VC_ENEMY_BASE_HP,
    TILE_CHANNELS, TILE_REWARD, TILE_RESPAWN_STEPS,
    BLAST_RADIUS, BASE_MAX_HP, FREEZE_TURNS,
    DIR_RIGHT, DIR_DOWN, DIR_LEFT, DIR_UP,
    VC_ROWS, VC_COLS, VC_AGENT_ROW, VC_AGENT_COL,
)

# Cell type codes — only OPEN / UNKNOWN needed now; walls are tracked as edges
UNKNOWN = 0
OPEN    = 1

CARDINALS = [(1, 0), (-1, 0), (0, 1), (0, -1)]
DIAGONALS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]


class EnemyInfo:
    """Short-lived tracker for one visible enemy agent."""

    def __init__(self, pos: Tuple[int, int], step: int):
        self.pos               = pos
        self.prev_pos          = pos
        self.hp                = 1.0       # normalised 0–1
        self.frozen_ticks      = 0
        self.last_seen         = step
        # 718_audited C1: env-step anchor for freeze countdown (-1 = not
        # frozen). frozen_ticks recomputed from (step - frozen_since_step)
        # so it stays correct across observation gaps.
        self.frozen_since_step: int = -1

    def velocity(self) -> Tuple[int, int]:
        if self.frozen_ticks > 0:
            return (0, 0)
        return (self.pos[0] - self.prev_pos[0], self.pos[1] - self.prev_pos[1])

    def predicted_pos(self, steps_ahead: int = 1) -> Tuple[int, int]:
        vx, vy = self.velocity()
        return (self.pos[0] + vx * steps_ahead, self.pos[1] + vy * steps_ahead)


class TileRecord:
    """Tracks a collectible tile and when it was last collected.

    v17 (F4): env uses a PER-CELL respawn map [base//4, base] = [10, 40].
    clean6 assumed flat 40 → missed fast-respawn centre tiles. F4 learns
    each tile's actual respawn delay from observation, clamped [8, 50].
    """

    def __init__(self, channel: int, step_collected: int = -1):
        self.channel         = channel
        self.step_collected  = step_collected
        self.learned_respawn = TILE_RESPAWN_STEPS

    def is_present(self, current_step: int) -> bool:
        if self.step_collected < 0:
            return True
        return (current_step - self.step_collected) >= self.learned_respawn

    def observe_respawn(self, current_step: int) -> None:
        if self.step_collected < 0:
            return
        elapsed = current_step - self.step_collected
        if 8 <= elapsed <= 50:
            self.learned_respawn = elapsed


class WorldModel:
    """Persistent map and intelligence state for one agent per episode."""

    def __init__(self, grid_size: int = 16):
        self.grid_size   = grid_size
        # OPEN/UNKNOWN per cell (walls are tracked as edges, not cell occupancy)
        self.cell_type   = np.zeros((grid_size, grid_size), dtype=np.int8)
        self.bomb_timer  = np.zeros((grid_size, grid_size), dtype=np.float32)

        # Edge sets: frozenset of two adjacent (x,y) tuples (used by BFS)
        self.struct_edges : Set[frozenset] = set()   # indestructible walls
        self.dest_edges   : Set[frozenset] = set()   # destructible walls (removed when blown)

        # v1b86 AUDIT FIX #4: directional wall-bit grid mirroring the env's
        # `state` bits 0-3 EXACTLY (0=+x,1=+y,2=-x,3=-y). Blast LOS reads
        # state[cx,cy]&(1<<d); the symmetric edge model couldn't represent
        # the map BORDER (edge sets skip OOB) and wasn't bit-exact, so blast
        # was under-reported near edges (→ standing in real blast = the
        # damage leak). Border walls are seeded now (you can't blast off-map).
        self.wall_bits = np.zeros((grid_size, grid_size), dtype=np.uint8)
        for i in range(grid_size):
            self.wall_bits[0, i]              |= (1 << 2)   # LEFT  border (-x)
            self.wall_bits[grid_size - 1, i]  |= (1 << 0)   # RIGHT border (+x)
            self.wall_bits[i, 0]              |= (1 << 3)   # UP    border (-y)
            self.wall_bits[i, grid_size - 1]  |= (1 << 1)   # DOWN  border (+y)

        # Enemy bases: pos -> HP fraction (0–1)
        self.enemy_bases : Dict[Tuple[int, int], float] = {}
        # Live enemy agents
        self.enemies     : Dict[str, EnemyInfo]         = {}
        self._enemy_key  = 0

        # Known tiles
        self.tiles       : Dict[Tuple[int, int], TileRecord] = {}

        # Our own base
        self.ally_base   : Optional[Tuple[int, int]] = None

        # Step counter
        self.step        = 0

        # Symmetry predictions (filled on first update)
        self._sym_guesses    : List[Tuple[int, int]] = []
        self._sym_done       = False

        # v1b81: anti-loop visit history (last N positions of this agent)
        self._visit_history  : Deque[Tuple[int, int]] = deque(maxlen=20)

        # v1b86_v5: per-base HP-drop memory for the assault-magnet sensor.
        self._prev_base_hp : Dict[Tuple[int, int], float] = {}
        self._base_drop    : Dict[Tuple[int, int], bool]  = {}

        # 718_innov Feature 2: per-base HP history for predictive scoring.
        # Maps base_pos -> deque of (step, hp_frac) observations. Used to
        # compute a recent HP-drop rate, so the planner can ANTICIPATE when
        # a base will be near-dead and target it for a LAST_HIT in time.
        self._base_hp_history: Dict[Tuple[int, int], Deque[Tuple[int, float]]] = {}
        self._HP_HISTORY_MAX = 8

        # 718_innov Feature 3: own-bomb timer grid. Separate from bomb_timer
        # which tracks ENEMY bombs only. ally_bomb_timer[y, x] = ticks until
        # detonation (0 = not present). Used by multi_target_score to avoid
        # double-targeting bases/enemies already covered by our own pending
        # bombs.
        self.ally_bomb_timer = np.zeros((grid_size, grid_size), dtype=np.float32)

    # ------------------------------------------------------------------
    # Main update — call once per env step BEFORE making decisions
    # ------------------------------------------------------------------

    def update(self, obs: dict) -> None:
        self.step += 1

        vc        = obs['agent_viewcone']      # (7, 5, 25)
        direction = int(obs['direction'])
        ax, ay    = int(obs['location'][0]),      int(obs['location'][1])
        bx, by    = int(obs['base_location'][0]), int(obs['base_location'][1])

        self.ally_base          = (bx, by)
        self.cell_type[ay, ax]  = OPEN
        self.bomb_timer[ay, ax] = 0.0

        # Remove stale enemy records (not seen for 5+ steps)
        for k in [k for k, e in self.enemies.items()
                  if self.step - e.last_seen > 5]:
            del self.enemies[k]

        # Decay bomb timers (viewcone overwrites visible cells below)
        self.bomb_timer       = np.maximum(0, self.bomb_timer - 1)
        # 718_innov Feature 3: also decay our own bomb timer grid
        self.ally_bomb_timer  = np.maximum(0, self.ally_bomb_timer - 1)

        # ---- Agent viewcone ----
        for vr in range(VC_ROWS):
            for vc_c in range(VC_COLS):
                ch = vc[vr, vc_c]
                if ch[VC_VISIBLE] < 0.5:
                    continue
                wx, wy = self._vc_to_world(vr, vc_c, ax, ay, direction)
                if self._in_bounds(wx, wy):
                    self._update_cell(wx, wy, ch)

        # ---- Base viewcone (axis-aligned square centred on ally base) ----
        bvc = obs.get('base_viewcone')
        if bvc is not None:
            S   = bvc.shape[0]
            mid = S // 2
            for vr in range(S):
                for vc_c in range(S):
                    ch = bvc[vr, vc_c]
                    if ch[VC_VISIBLE] < 0.5:
                        continue
                    # Row → x offset, Col → y offset (matches build_radius_view)
                    wx = bx + (vr   - mid)
                    wy = by + (vc_c - mid)
                    if self._in_bounds(wx, wy):
                        self._update_cell(wx, wy, ch)

        # ---- Symmetry predictions ----
        if not self._sym_done:
            self._sym_done    = True
            self._sym_guesses = self._predict_symmetric_bases(bx, by)
        # v1b86_v1 #6: once we've actually SEEN an enemy base it pins the
        # 6-fold ring's phase/radius far better than our own snap-noisy base
        # alone. Re-solve the ring from every known anchor (own + observed)
        # and regenerate the remaining-base predictions each tick.
        if self.enemy_bases:
            refined = self._refine_symmetric_bases(bx, by)
            if refined:
                self._sym_guesses = refined

        # Prune sym-guesses where we can see the cell but there is no base
        self._sym_guesses = [
            p for p in self._sym_guesses
            if self.cell_type[p[1], p[0]] == UNKNOWN or p in self.enemy_bases
        ]

        # v1b86_v5: per-base HP-drop detection (vs last observation).
        self._base_drop = {}
        for pos, hpf in self.enemy_bases.items():
            prev = self._prev_base_hp.get(pos)
            self._base_drop[pos] = (prev is not None and hpf < prev - 1e-3)
            # 718_innov Feature 2: append this observation to history.
            if pos not in self._base_hp_history:
                self._base_hp_history[pos] = deque(maxlen=self._HP_HISTORY_MAX)
            self._base_hp_history[pos].append((self.step, hpf))
        self._prev_base_hp = dict(self.enemy_bases)
        # Drop history for bases no longer in enemy_bases (destroyed)
        for pos in list(self._base_hp_history.keys()):
            if pos not in self.enemy_bases:
                self._base_hp_history.pop(pos, None)

    # ------------------------------------------------------------------
    # v1b86_v5: assault-magnet sensor.
    # Post-hotfix simultaneity: every attacker of a base gets the FULL +20
    # damage (only the +50 bonus splits). So a base other teams are already
    # attacking is the highest reward-per-bomb target — one bomb buys a full
    # +20 now (no travel to an empty base) plus bonus-share upside. True if
    # the base lost HP since last seen, OR an enemy bomb already covers it,
    # OR an unfrozen enemy is on/adjacent to it. Works on predicted cells.
    # ------------------------------------------------------------------
    def base_under_assault(self, pos: Tuple[int, int]) -> bool:
        if self._base_drop.get(pos, False):
            return True
        bx, by = pos
        if np.any(self.bomb_timer > 0):
            ys, xs = np.where(self.bomb_timer > 0)
            for ex, ey in zip(xs.tolist(), ys.tolist()):
                if pos in set(self.get_blast_cells(int(ex), int(ey))):
                    return True
        for e in self.enemies.values():
            if e.frozen_ticks > 0:
                continue
            if abs(e.pos[0] - bx) + abs(e.pos[1] - by) <= 1:
                return True
        return False

    # ------------------------------------------------------------------
    # 718_innov Feature 3: own-bomb coverage query
    # ------------------------------------------------------------------
    def target_covered_by_own_bomb(self, target_pos: Tuple[int, int]) -> bool:
        """True if any of our own pending bombs has `target_pos` in its
        blast LOS. Used to avoid double-bombing a target."""
        if not np.any(self.ally_bomb_timer > 0):
            return False
        ys, xs = np.where(self.ally_bomb_timer > 0)
        for by, bx in zip(ys.tolist(), xs.tolist()):
            if target_pos in set(self.get_blast_cells(int(bx), int(by))):
                return True
        return False

    # ------------------------------------------------------------------
    # 718_innov Feature 2: predictive HP estimation
    # ------------------------------------------------------------------
    def predict_base_hp_at(self, pos: Tuple[int, int], future_step: int) -> float:
        """Predict the HP fraction of base at `pos` at `future_step`.

        Uses a linear extrapolation from the recent HP history. If we have
        too few samples (<2), returns current HP unchanged. Clamps to [0, 1].
        Drops > HP_CAP_DROP per tick are flagged as bombing events and
        truncated (avoid runaway extrapolation from a single big drop).
        """
        if pos not in self.enemy_bases:
            return 0.0
        hist = self._base_hp_history.get(pos)
        if hist is None or len(hist) < 2:
            return self.enemy_bases[pos]
        # Compute average per-tick HP delta over the last (N) observations.
        # Use first and last sample for slope; gives the average rate.
        (t_first, hp_first) = hist[0]
        (t_last,  hp_last)  = hist[-1]
        dt = t_last - t_first
        if dt <= 0:
            return self.enemy_bases[pos]
        rate = (hp_last - hp_first) / dt    # negative = base losing HP
        # Cap rate to avoid runaway predictions from a single big bomb
        # (BOMB_DAMAGE / BASE_MAX_HP = 0.2/tick maximum sustained drop).
        if rate < -0.2:
            rate = -0.2
        delta = future_step - t_last
        predicted = hp_last + rate * delta
        return max(0.0, min(1.0, predicted))

    # ------------------------------------------------------------------
    # Query API
    # ------------------------------------------------------------------

    def can_step(self, x: int, y: int, nx: int, ny: int) -> bool:
        """True if no wall edge exists between (x,y) and (nx,ny)."""
        if not self._in_bounds(nx, ny):
            return False
        edge = frozenset({(x, y), (nx, ny)})
        return edge not in self.struct_edges and edge not in self.dest_edges

    def is_walkable(self, x: int, y: int) -> bool:
        """All in-bounds cells are walkable; walls are edge-based."""
        return self._in_bounds(x, y)

    # v1b86 AUDIT FIX: faithful port of the env blast (dynamics._directional_blast
    # Pass 1). The old code used a Manhattan DIAMOND (13 cells) with a custom
    # round() interpolation. The env uses a Chebyshev SQUARE (ox±r × oy±r,
    # 25 cells) with supercover_line + a specific diagonal-corner rule. Every
    # bomb was mis-modelled → wasted base shots + standing in real blast
    # thinking it was safe. This replicates helpers.supercover_line and
    # helpers._los_to_tile EXACTLY, with the env's per-cell wall bits backed
    # by our edge sets (env dir: 0=+x,1=+y,2=-x,3=-y).

    def _wall_bit(self, cx: int, cy: int, d: int) -> bool:
        """Exactly `state[cx,cy] & (1<<d)` — reads the directional wall-bit
        grid (includes seeded border walls). d: 0=+x 1=+y 2=-x 3=-y."""
        if not (0 <= cx < self.grid_size and 0 <= cy < self.grid_size):
            return True   # off-map: treat as wall (blast can't leave grid)
        return bool(self.wall_bits[cx, cy] & (1 << d))

    @staticmethod
    def _supercover(x0: int, y0: int, x1: int, y1: int):
        """Exact port of helpers.supercover_line."""
        tiles = [(x0, y0)]
        dx = x1 - x0
        dy = y1 - y0
        nx, ny = abs(dx), abs(dy)
        sx = 1 if dx > 0 else -1 if dx < 0 else 0
        sy = 1 if dy > 0 else -1 if dy < 0 else 0
        px, py = x0, y0
        ix = iy = 0
        while ix < nx or iy < ny:
            if (1 + 2 * ix) * ny == (1 + 2 * iy) * nx:
                px += sx; py += sy; ix += 1; iy += 1
            elif (1 + 2 * ix) * ny < (1 + 2 * iy) * nx:
                px += sx; ix += 1
            else:
                py += sy; iy += 1
            tiles.append((px, py))
        return tiles

    def _los_to_tile(self, ox: int, oy: int, tx: int, ty: int) -> bool:
        """Exact port of helpers._los_to_tile (edge-set backed)."""
        if tx == ox and ty == oy:
            return True
        path = self._supercover(ox, oy, tx, ty)
        for i in range(len(path) - 1):
            cx, cy = path[i]
            nx, ny = path[i + 1]
            dx, dy = nx - cx, ny - cy
            if dx != 0 and dy != 0:
                h_dir = 0 if dx > 0 else 2
                v_dir = 1 if dy > 0 else 3
                h_blocked = self._wall_bit(cx, cy, h_dir) or self._wall_bit(nx, cy, v_dir)
                v_blocked = self._wall_bit(cx, cy, v_dir) or self._wall_bit(cx, ny, h_dir)
                if h_blocked and v_blocked:
                    return False
            else:
                d_val = 0 if dx == 1 else 1 if dy == 1 else 2 if dx == -1 else 3
                if self._wall_bit(cx, cy, d_val):
                    return False
        return True

    def get_blast_cells(self, bomb_x: int, bomb_y: int) -> List[Tuple[int, int]]:
        """Chebyshev-square blast with the env's exact LOS (matches
        dynamics._directional_blast Pass 1)."""
        r = BLAST_RADIUS
        gs = self.grid_size
        hit: List[Tuple[int, int]] = []
        for tx in range(max(0, bomb_x - r), min(gs, bomb_x + r + 1)):
            for ty in range(max(0, bomb_y - r), min(gs, bomb_y + r + 1)):
                if self._los_to_tile(bomb_x, bomb_y, tx, ty):
                    hit.append((tx, ty))
        return hit

    def dangerous_cells(self, max_timer: float = 99.0) -> set:
        """All cells in blast range of any known bomb with timer ≤ max_timer."""
        danger: Set[Tuple[int, int]] = set()
        ys, xs = np.where(
            (self.bomb_timer > 0) & (self.bomb_timer <= max_timer)
        )
        for bx, by in zip(xs.tolist(), ys.tolist()):
            for cell in self.get_blast_cells(bx, by):
                danger.add(cell)
        return danger

    def future_danger_map(self, horizon: int = 4) -> Dict[Tuple[int, int], int]:
        """{cell: earliest_step_until_blast} over the next `horizon` ticks.
        Step 0 = explodes this tick. Cells not in the dict are safe over horizon."""
        out: Dict[Tuple[int, int], int] = {}
        ys, xs = np.where(self.bomb_timer > 0)
        for bx, by in zip(xs.tolist(), ys.tolist()):
            t = int(np.floor(float(self.bomb_timer[by, bx])))
            if t > horizon:
                continue
            for cell in self.get_blast_cells(bx, by):
                if cell not in out or t < out[cell]:
                    out[cell] = t
        return out

    def note_visit(self, pos: Tuple[int, int]) -> None:
        """v1b81: record the agent's position for anti-loop scoring."""
        self._visit_history.append(pos)

    def visit_count(self, pos: Tuple[int, int]) -> int:
        return self._visit_history.count(pos)

    def enemy_bomb_threat_cells(self) -> Set[Tuple[int, int]]:
        """Cells an enemy could blast by placing a bomb on their next turn.
        Excludes frozen enemies. Computed from each visible enemy's current cell."""
        out: Set[Tuple[int, int]] = set()
        for e in self.enemies.values():
            if e.frozen_ticks > 0:
                continue
            ex, ey = e.pos
            if not self._in_bounds(ex, ey):
                continue
            for cell in self.get_blast_cells(ex, ey):
                out.add(cell)
        return out

    def is_in_blast_zone(self, x: int, y: int) -> bool:
        return (x, y) in self.dangerous_cells()

    def enemy_base_hp_absolute(self, pos: Tuple[int, int]) -> float:
        """HP of enemy base at pos in absolute points (0–BASE_MAX_HP)."""
        return self.enemy_bases.get(pos, 1.0) * BASE_MAX_HP

    def known_enemy_bases(self) -> List[Tuple[int, int]]:
        return list(self.enemy_bases.keys())

    def candidate_enemy_bases(self) -> List[Tuple[int, int]]:
        """Confirmed + symmetry-predicted enemy base positions."""
        known  = set(self.enemy_bases.keys())
        extras = [p for p in self._sym_guesses
                  if p not in known and self._in_bounds(*p)]
        return list(known) + extras

    def available_tiles(self) -> List[Tuple[Tuple[int, int], int, float]]:
        """(pos, channel, reward) for tiles that are present or should have respawned."""
        return [
            (pos, rec.channel, TILE_REWARD[rec.channel])
            for pos, rec in self.tiles.items()
            if rec.is_present(self.step)
        ]

    def mark_tile_collected(self, pos: Tuple[int, int]) -> None:
        if pos in self.tiles:
            self.tiles[pos].step_collected = self.step

    def unexplored_frontier(self) -> List[Tuple[int, int]]:
        """OPEN cells adjacent to at least one UNKNOWN cell."""
        frontier = []
        for y in range(self.grid_size):
            for x in range(self.grid_size):
                if self.cell_type[y, x] != OPEN:
                    continue
                for dx, dy in CARDINALS:
                    nx, ny = x + dx, y + dy
                    if self._in_bounds(nx, ny) and self.cell_type[ny, nx] == UNKNOWN:
                        frontier.append((x, y))
                        break
        return frontier

    def threat_level_to_base(self) -> float:
        """0–1 score of how much danger our base is in."""
        if self.ally_base is None:
            return 0.0
        bx, by = self.ally_base
        score  = 0.0
        if (bx, by) in self.dangerous_cells():
            score += 0.8
        for enemy in self.enemies.values():
            dist = abs(enemy.pos[0] - bx) + abs(enemy.pos[1] - by)
            if dist <= 4:
                score += (4 - dist) / 4.0 * 0.3
        return min(1.0, score)

    def frozen_enemies(self) -> List[EnemyInfo]:
        return [e for e in self.enemies.values() if e.frozen_ticks > 0]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_cell(self, wx: int, wy: int, ch: np.ndarray) -> None:
        # Mark cell as known-open
        self.cell_type[wy, wx] = OPEN

        # v1b86 AUDIT FIX: the env sets a WALL_* presence bit for EVERY wall
        # plus a matching DWALL_* bit for the destructible ones. The old code
        # added every WALL_* edge to the permanent struct_edges set, so once
        # a destructible wall was bombed open it stayed a phantom wall forever
        # (dest_edges.discard couldn't touch struct_edges). Over a match,
        # ~40% of walls are destructible and progressively get destroyed →
        # the map fills with phantom walls and BFS navigation collapses.
        # Now: only TRULY indestructible walls (WALL set, DWALL clear) are
        # permanent; destructible ones live only in dest_edges (add/remove).
        # (wall_ch, dwall_ch, (dx,dy), env_bit)  env_bit: 0=+x 1=+y 2=-x 3=-y
        WALL_DIR_PAIRS = (
            (VC_WALL_E, VC_DWALL_E, ( 1,  0), 0),
            (VC_WALL_S, VC_DWALL_S, ( 0,  1), 1),
            (VC_WALL_W, VC_DWALL_W, (-1,  0), 2),
            (VC_WALL_N, VC_DWALL_N, ( 0, -1), 3),
        )
        # Maintain the directional wall-bit grid (mirrors env state bits 0-3,
        # ANY wall — structural or destructible — since blast LOS blocks on
        # presence). Border bits are permanent and never cleared.
        gs = self.grid_size
        for wch, dch, _delta, bit in WALL_DIR_PAIRS:
            present = (ch[wch] > 0.5) or (ch[dch] > 0.5)
            on_border = (
                (bit == 0 and wx == gs - 1) or (bit == 1 and wy == gs - 1) or
                (bit == 2 and wx == 0)      or (bit == 3 and wy == 0)
            )
            if present:
                self.wall_bits[wx, wy] |= (1 << bit)
            elif not on_border:
                self.wall_bits[wx, wy] &= ~np.uint8(1 << bit)
        # struct_edges = INDESTRUCTIBLE walls only (truly permanent, never
        # removed — the env can encode a shared wall on only one cell's side,
        # so deleting on re-observation from the other side would lose a real
        # wall). dest_edges = destructible walls, add/removed as observed
        # (handles bomb-opened corridors). The bug was destructibles being
        # added to the permanent set; gating the struct add on "not
        # destructible" fixes the phantoms without dropping real walls.
        for wch, dch, (ddx, ddy), _bit in WALL_DIR_PAIRS:
            nx, ny = wx + ddx, wy + ddy
            if not self._in_bounds(nx, ny):
                continue
            edge = frozenset({(wx, wy), (nx, ny)})
            wall_present = ch[wch] > 0.5
            destructible = ch[dch] > 0.5
            if wall_present and not destructible:
                self.struct_edges.add(edge)        # permanent
            if destructible:
                self.dest_edges.add(edge)
            else:
                self.dest_edges.discard(edge)      # bombed open / none

        # Tile tracking (v17 F4: learn per-cell respawn delays)
        found = False
        for tile_ch in TILE_CHANNELS:
            if ch[tile_ch] > 0.5:
                if (wx, wy) in self.tiles:
                    # v17: tile re-appeared — learn the actual respawn delay.
                    self.tiles[(wx, wy)].observe_respawn(self.step)
                    self.tiles[(wx, wy)].channel = tile_ch
                    self.tiles[(wx, wy)].step_collected = -1
                else:
                    self.tiles[(wx, wy)] = TileRecord(tile_ch, step_collected=-1)
                found = True
                break
        if not found and (wx, wy) in self.tiles:
            rec = self.tiles[(wx, wy)]
            if rec.step_collected < 0:
                rec.step_collected = self.step  # tile just disappeared

        # Enemy base HP
        if ch[VC_ENEMY_BASE] > 0.5:
            self.enemy_bases[(wx, wy)] = float(ch[VC_ENEMY_BASE_HP])
        elif (wx, wy) in self.enemy_bases and ch[VC_VISIBLE] > 0.5:
            # We can see this cell but the base is gone — it was destroyed
            del self.enemy_bases[(wx, wy)]

        # Enemy agents
        if ch[VC_ENEMY_AGENT] > 0.5:
            self._update_enemy(wx, wy, ch)

        # v1b86 AUDIT FIX: track ENEMY bombs only. FFA same-team filter →
        # our own bomb can't hurt us, so flagging it as danger just made the
        # agent flee its own harmless bombs and waste ticks. Only enemy
        # bombs feed dangerous_cells / the FLEE override.
        #
        # v1b86_v7_v1 BUG FIX: a bomb's displayed ENEMY_BOMB_TIMER reaches 0
        # while it is still on the board, ONE round before its detonation
        # (env phase order: move→detonate; created timer ticks to 0 in the
        # obs the round before the blast). The old guard `enemy_timer > 0`
        # excluded that exact frame and the `else` zeroed bomb_timer, so the
        # most imminent bomb was ERASED from dangerous_cells() → no FLEE, and
        # BFS would route through it, on the single lethal tick. Now: any
        # present enemy bomb is dangerous regardless of displayed timer.
        # Store enemy_timer+1 (displayed T actually detonates in T+1 rounds),
        # which also corrects future_danger_map's off-by-one. Widening danger
        # by one tick is the safe direction; own bombs are still excluded.
        enemy_timer = float(ch[VC_ENEMY_BOMB_TIMER])
        if ch[VC_ENEMY_BOMB] > 0.5:
            self.bomb_timer[wy, wx] = max(
                self.bomb_timer[wy, wx], enemy_timer + 1.0
            )
        else:
            self.bomb_timer[wy, wx] = 0.0

        # 718_innov Feature 3: parallel tracking for our OWN bombs via
        # VC_ALLY_BOMB. Same +1 offset convention as enemy bombs. Used by
        # multi_target_score to discount targets already covered by our
        # pending bombs (avoids wasteful double-bombing).
        ally_timer = float(ch[VC_ALLY_BOMB_TIMER])
        if ch[VC_ALLY_BOMB] > 0.5:
            self.ally_bomb_timer[wy, wx] = max(
                self.ally_bomb_timer[wy, wx], ally_timer + 1.0
            )
        else:
            self.ally_bomb_timer[wy, wx] = 0.0

    def _update_enemy(self, wx: int, wy: int, ch: np.ndarray) -> None:
        hp  = float(ch[VC_ENEMY_AGENT_HP])
        pos = (wx, wy)

        # Match to known enemy by proximity
        best_k, best_d = None, 3
        for k, e in self.enemies.items():
            d = abs(e.pos[0] - wx) + abs(e.pos[1] - wy)
            if d < best_d:
                best_k, best_d = k, d

        if best_k is not None:
            e = self.enemies[best_k]
            # 718_audited E4: zero out velocity when there's an observation
            # gap (>1 tick since last_seen). Old code blindly set prev_pos =
            # current pos, so velocity() returned (Δpos / 1 tick) instead of
            # (Δpos / gap_ticks), over-predicting position in multi_target_
            # score's 3-horizon checks.
            if self.step - e.last_seen <= 1:
                e.prev_pos = e.pos
            else:
                e.prev_pos = pos               # cancel velocity on gap
            e.pos       = pos
            e.hp        = hp
            e.last_seen = self.step
            # 718_audited C1: anchor frozen countdown to env step so it's
            # correct across observation gaps.
            if hp < 0.01:
                if e.frozen_since_step < 0:
                    e.frozen_since_step = self.step      # first seen frozen
                elapsed = self.step - e.frozen_since_step
                e.frozen_ticks = max(0, FREEZE_TURNS - elapsed)
            else:
                e.frozen_since_step = -1
                e.frozen_ticks = 0
        else:
            k                 = f'e{self._enemy_key}'
            self._enemy_key  += 1
            ei                = EnemyInfo(pos, self.step)
            ei.hp             = hp
            if hp < 0.01:
                ei.frozen_since_step = self.step
                ei.frozen_ticks      = FREEZE_TURNS
            self.enemies[k]   = ei

    def _vc_to_world(self, vr: int, vc: int,
                     ax: int, ay: int, direction: int) -> Tuple[int, int]:
        """
        Convert viewcone index (vr, vc) → world (wx, wy).

        Viewcone layout: VC_AGENT_ROW=2, VC_AGENT_COL=2.
          vr=0 → 2 cells behind the agent
          vr=2 → agent's own cell
          vr=6 → 4 cells ahead

        Derived from view_to_world() in til_environment/helpers.py.
        """
        fwd = vr - VC_AGENT_ROW   # forward offset (positive = ahead)
        lat = vc - VC_AGENT_COL   # lateral offset (positive = right of facing)

        if direction == DIR_RIGHT:
            return ax + fwd, ay + lat
        elif direction == DIR_DOWN:
            return ax - lat, ay + fwd
        elif direction == DIR_LEFT:
            return ax - fwd, ay - lat
        else:   # DIR_UP
            return ax + lat, ay - fwd

    def _in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.grid_size and 0 <= y < self.grid_size

    def _predict_symmetric_bases(self, bx: int, by: int) -> List[Tuple[int, int]]:
        """v1b86 AUDIT FIX: exact generator geometry, not heuristic guesses.

        arena._base_rooms places all num_teams (6) bases on a ring around the
        map centre at angles phase_offset + 2*pi*t/6, identical radius. Our
        own base IS one of those 6 points, so it encodes the phase. The other
        5 are our position rotated by k*60deg about the centre — computed
        exactly. The old code used 90deg rotations + reflections (wrong for a
        6-fold ring) and only hit the diametrically-opposite base by luck,
        capping base destruction at ~0.6/match regardless of EV priority.
        """
        import math
        gs = self.grid_size
        cx, cy = (gs - 1) / 2.0, (gs - 1) / 2.0
        n_teams = 6                       # contest default (config num_teams)
        dx, dy = bx - cx, by - cy
        r = math.hypot(dx, dy)
        if r < 1e-6:
            return []
        th0 = math.atan2(dy, dx)
        out: List[Tuple[int, int]] = []
        for k in range(1, n_teams):
            th = th0 + 2.0 * math.pi * k / n_teams
            gx = int(round(cx + r * math.cos(th)))
            gy = int(round(cy + r * math.sin(th)))
            if self._in_bounds(gx, gy) and (gx, gy) != (bx, by):
                out.append((gx, gy))
        return out

    def _refine_symmetric_bases(self, bx: int, by: int) -> List[Tuple[int, int]]:
        """v1b86_v1 #6: solve the 6-fold ring from ALL known anchors.

        Each true base sits at angle φ ≡ phase (mod 2π/6); _find_open_tile
        snapping perturbs φ by a tile or two. A circular mean of every
        anchor's angle at frequency n=6 (which collapses the 6-fold
        symmetry into one estimate) cancels that snap noise, and averaging
        the radii over more samples sharpens R. Far better than the
        single-anchor (own-base-only) prediction.
        """
        import math
        gs = self.grid_size
        cx, cy = (gs - 1) / 2.0, (gs - 1) / 2.0
        n = 6
        P = 2.0 * math.pi / n
        anchors = [(bx, by)] + list(self.enemy_bases.keys())
        sin_s = cos_s = 0.0
        rs: List[float] = []
        for px, py in anchors:
            ddx, ddy = px - cx, py - cy
            rr = math.hypot(ddx, ddy)
            if rr < 1e-6:
                continue
            rs.append(rr)
            a = math.atan2(ddy, ddx)
            sin_s += math.sin(a * n)
            cos_s += math.cos(a * n)
        if not rs or (sin_s == 0.0 and cos_s == 0.0):
            return []
        phase = math.atan2(sin_s, cos_s) / n
        R = sum(rs) / len(rs)
        known = set(self.enemy_bases.keys())
        seen: Set[Tuple[int, int]] = set()
        out: List[Tuple[int, int]] = []
        for k in range(n):
            th = phase + P * k
            gx = int(round(cx + R * math.cos(th)))
            gy = int(round(cy + R * math.sin(th)))
            if not self._in_bounds(gx, gy):
                continue
            if (gx, gy) == (bx, by) or (gx, gy) in known or (gx, gy) in seen:
                continue
            seen.add((gx, gy))
            out.append((gx, gy))
        return out
