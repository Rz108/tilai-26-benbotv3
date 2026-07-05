"""Survival-first deterministic agent.

Strategy: the win condition is *survival* (co-win at the turn limit), so the
agent turtles: redundant Bases (elimination needs ALL completed Bases dead),
a Mine-driven economy (rich tiles first), peace treaties with everyone it
meets, and an artillery-backed garrison that focus-fires anything that comes
within defensive range. It never chases enemies across the map.

All decisions are deterministic (sorted iteration, no randomness) so offline
A/B runs are reproducible.
"""

from __future__ import annotations

from agent_base import PlayerAgent
from engine.actions import (
    ActionPayload,
    AttackAction,
    ConstructBuildingAction,
    MoveAction,
    ProduceUnitAction,
    ProposeTreatyAction,
    RespondTreatyAction,
)
from engine.constants import BUILDING_STATS, UNIT_STATS
from engine.hex_grid import HexCoord, HexGrid

# ── tuning knobs ──────────────────────────────────────────────────────────────

DEFEND_RADIUS = 7          # engage enemies within this range of our buildings
CHASE_LIMIT = 10           # never move further than this from our nearest base
RETREAT_HP_FRAC = 0.35     # units below this HP fraction fall back
PROPOSE_EVERY = 20         # re-propose peace to a player every N turns
MAX_ARMY = 32              # stop producing units past this count
TREATY_CUTOFF = 200        # mirrors engine TREATY_CUTOFF_TURN

# how much we want a target dead (per point of damage-value scoring)
TYPE_VALUE = {
    "Bomber": 90, "Artillery": 80, "Tank": 60, "Fighter": 55,
    "Infantry": 40, "Medic": 30, "Scout": 25,
    "Base": 35, "Airbase": 30, "Factory": 28, "Barracks": 25, "Mine": 20,
}

_PRODUCTION = {"Barracks": ("Infantry", "Scout", "Medic"),
               "Factory": ("Tank", "Artillery"),
               "Airbase": ("Fighter", "Bomber")}


def _key(c) -> tuple[int, int]:
    return (c.q, c.r) if isinstance(c, HexCoord) else (c["q"], c["r"])


class AlgoAgent(PlayerAgent):
    def __init__(self) -> None:
        self._reset()

    def _reset(self) -> None:
        self.terrain: dict[tuple[int, int], str] = {}
        self.last_turn = -1
        self.proposed_turn: dict[str, int] = {}
        self.pending_units: list[tuple[int, str]] = []  # (turn due, unit type)
        self.scout_heading = 0
        self._move_costs: dict[HexCoord, int] = {}
        self.treaty_breaking = False
        # intel: enemy bases ever seen (fog forgets, we don't) + per-player
        # aggression scores (units they parked in our defensive zone)
        self.enemy_bases: dict[str, tuple[int, int, str]] = {}  # id->(q,r,owner)
        self.aggression: dict[str, float] = {}
        self.strike: dict | None = None  # active counter-strike, else None
        self.dead: set[str] = set()      # eliminated players (from system chat)

    # ── entry point ───────────────────────────────────────────────────────────

    async def decide(self, observation: dict) -> ActionPayload:
        pid = observation["player_id"]
        turn = observation.get("turn_number", 0)
        try:
            actions = self._decide(observation, pid, turn)
        except Exception:
            actions = []
        return ActionPayload(player_id=pid, turn_number=turn, actions=actions)

    def _decide(self, obs: dict, pid: str, turn: int) -> list:
        if turn < self.last_turn:
            self._reset()
        self.last_turn = turn
        self.pending_units = [p for p in self.pending_units if p[0] > turn]

        grid = HexGrid(obs.get("map_width", 35), obs.get("map_height", 30))

        # parse observation -----------------------------------------------------
        # eliminated players: their units decay on their own and their
        # buildings are inert — never treat them as threats or strike targets
        for m in obs.get("global_chat", []):
            if (m.get("sender_id") == "__system__"
                    and isinstance(m.get("text"), str)
                    and m["text"].endswith("has been eliminated")):
                self.dead.add(m["text"][: -len(" has been eliminated")].strip())

        peace = {t["partner_id"] for t in obs.get("treaties", [])}
        own_units, own_blds, enemies, allies = [], [], [], []
        occupied: set[tuple[int, int]] = set()
        visible: set[tuple[int, int]] = set()
        seen_ids: set[str] = set()
        for tile in obs.get("visible_tiles", []):
            tk = (tile["q"], tile["r"])
            visible.add(tk)
            self.terrain[tk] = tile.get("terrain", "normal")
            for e in tile.get("entities", []):
                occupied.add((e["q"], e["r"]))
                seen_ids.add(e["id"])
                if e["owner_id"] == pid:
                    (own_blds if e["type"] in BUILDING_STATS else own_units).append(e)
                else:
                    if e["type"] == "Base":
                        self.enemy_bases[e["id"]] = (e["q"], e["r"], e["owner_id"])
                    if e["owner_id"] in peace:
                        allies.append(e)
                    elif e["owner_id"] not in self.dead:
                        enemies.append(e)
        # forget bases that are destroyed or whose owner is eliminated
        for bid, (q, r, ow) in list(self.enemy_bases.items()):
            if ow in self.dead or ((q, r) in visible and bid not in seen_ids):
                del self.enemy_bases[bid]
        own_units.sort(key=lambda e: e["id"])
        own_blds.sort(key=lambda e: e["id"])
        enemies.sort(key=lambda e: e["id"])

        gold = obs.get("resources", {}).get("gold", 0)
        complete = [b for b in own_blds if b.get("is_complete")]
        bases = [b for b in own_blds if b["type"] == "Base"]
        home = self._home(grid, bases, own_blds)
        # per-turn pathing cost map (known difficult terrain costs 2 to enter)
        self._move_costs = {HexCoord(*k): 2 for k, t in self.terrain.items()
                            if t == "difficult"}
        # a partner winding down a treaty becomes attackable in <=5 turns: surge.
        # Also surge ahead of the treaty cutoff (turn 200): every peace pact is
        # voided at once and the last stretch is forced open war — have the
        # wall built BEFORE it starts.
        max_turns = obs.get("max_turns", 300)
        cutoff_soon = max_turns > TREATY_CUTOFF and turn >= TREATY_CUTOFF - 15
        self.treaty_breaking = cutoff_soon or any(
            t.get("breaking_in_turns") for t in obs.get("treaties", []))

        # aggression bookkeeping: who keeps sending units into our zone
        bld_coords = [HexCoord(b["q"], b["r"]) for b in own_blds]
        n_home_threats = 0
        for k in list(self.aggression):
            self.aggression[k] *= 0.97
        for e in enemies:
            if "attack_range" not in e:
                continue
            ec = HexCoord(e["q"], e["r"])
            if any(grid.distance(ec, c) <= DEFEND_RADIUS for c in bld_coords):
                self.aggression[e["owner_id"]] = (
                    self.aggression.get(e["owner_id"], 0.0) + 1.0)
                n_home_threats += 1

        self._update_strike(grid, own_units, peace, HexCoord(*home),
                            n_home_threats, turn)

        actions: list = []
        actions += self._diplomacy(obs, pid, turn)

        claimed: set[tuple[int, int]] = set(occupied)  # move/spawn destinations
        # reserve a landing pad next to each producer with units in flight —
        # gold is spent at enqueue and a unit due to spawn from a fully boxed
        # building is silently LOST, so never let our own movers fill the
        # last free tile around it
        for _due, _ut, bkey in self.pending_units:
            for n in grid.neighbors(HexCoord(*bkey)):
                if _key(n) not in claimed:
                    claimed.add(_key(n))
                    break
        actions += self._combat(grid, own_units, own_blds, enemies, allies,
                                home, claimed, turn)
        gold, build_actions = self._construction(grid, obs, gold, turn, own_blds,
                                                 complete, enemies, occupied,
                                                 visible, claimed)
        actions += build_actions
        actions += self._production(grid, gold, turn, own_units, complete,
                                    enemies, home, claimed)
        return actions

    # ── counter-strike: kill the base of a persistent aggressor ──────────────
    #
    # A neighbor that keeps feeding units into our zone is a permanent tax —
    # but eliminating them (destroying their last Base) makes their whole army
    # decay 10 HP/turn. When home is calm and we have surplus army, send a
    # small force (Bombers do 4x vs buildings) at the aggressor's base.

    AGGRO_THRESHOLD = 15.0
    STRIKE_RANGE = 14
    STRIKE_MIN_ARMY = 16

    def _update_strike(self, grid, own_units, peace, home_c,
                       n_home_threats, turn) -> None:
        alive = {u["id"] for u in own_units}
        if self.strike:
            self.strike["units"] &= alive
            if (self.strike["base_id"] not in self.enemy_bases
                    or self.strike["owner"] in peace
                    or len(self.strike["units"]) < 2
                    or turn > self.strike["expires"]):
                self.strike = None
        if self.strike is not None:
            return
        combat = [u for u in own_units if u.get("attack_range", 0) >= 1]
        # launch when home is calm — or the army is big enough to fight on
        # two fronts (the strike IS the pressure relief)
        if len(combat) < self.STRIKE_MIN_ARMY:
            return
        if n_home_threats > 3 and len(combat) < 28:
            return
        best = None
        for bid, (q, r, owner) in self.enemy_bases.items():
            if owner in peace:
                continue
            aggro = self.aggression.get(owner, 0.0)
            if aggro < self.AGGRO_THRESHOLD:
                continue
            d = grid.distance(home_c, HexCoord(q, r))
            if d > self.STRIKE_RANGE:
                continue
            key = (aggro, -d, bid)
            if best is None or key > best[0]:
                best = (key, bid, (q, r), owner)
        if best is None:
            return
        picks = {"Bomber": 2, "Fighter": 2, "Tank": 3, "Infantry": 2}
        force = []
        for u in sorted(combat, key=lambda x: x["id"]):
            if picks.get(u["type"], 0) > 0:
                picks[u["type"]] -= 1
                force.append(u["id"])
        if len(force) >= 4:
            self.strike = {"base_id": best[1], "coord": best[2],
                           "owner": best[3], "units": set(force),
                           "expires": turn + 40}

    # ── diplomacy: peace with everyone, always ────────────────────────────────

    def _diplomacy(self, obs: dict, pid: str, turn: int) -> list:
        if turn >= TREATY_CUTOFF:
            return []
        actions: list = []
        for prop in obs.get("incoming_treaty_proposals", []):
            actions.append(RespondTreatyAction(
                proposing_player_id=prop["proposer_id"], accept=True))
        partners = {t["partner_id"] for t in obs.get("treaties", [])}
        sent = 0
        for other in sorted(obs.get("known_players", [])):
            if other == pid or other in partners or sent >= 3:
                continue
            if turn - self.proposed_turn.get(other, -PROPOSE_EVERY) < PROPOSE_EVERY:
                continue
            actions.append(ProposeTreatyAction(target_player_id=other))
            self.proposed_turn[other] = turn
            sent += 1
        return actions

    # ── combat ────────────────────────────────────────────────────────────────

    def _combat(self, grid, own_units, own_blds, enemies, allies, home,
                claimed, turn) -> list:
        actions: list = []
        bld_coords = [HexCoord(b["q"], b["r"]) for b in own_blds]

        def near_us(e) -> int:
            ec = HexCoord(e["q"], e["r"])
            return min((grid.distance(ec, c) for c in bld_coords), default=99)

        threats = sorted(
            (e for e in enemies if near_us(e) <= DEFEND_RADIUS),
            key=lambda e: (-TYPE_VALUE.get(e["type"], 30) / (1 + near_us(e)), e["id"]),
        )

        pending: dict[str, int] = {}  # enemy id -> damage already assigned
        fighters = [u for u in own_units if u.get("attack_range", 0) >= 1]
        used: set[str] = set()

        def power(u) -> int:
            p = u.get("attack_power", 0)
            if self.terrain.get(_key(u)) == "elevated":
                p = int(p * 1.25)
            return p

        # 1. focus fire: secure kills on the highest-value threats first
        for e in threats:
            ec = HexCoord(e["q"], e["r"])
            need = e["hp"] - pending.get(e["id"], 0)
            if need <= 0:
                continue
            in_range = sorted(
                (u for u in fighters if u["id"] not in used
                 and 0 < grid.distance(HexCoord(u["q"], u["r"]), ec)
                 <= u["attack_range"]),
                key=lambda u: (-power(u), u["id"]))
            for u in in_range:
                if need <= 0:
                    break
                if u["type"] == "Artillery" and self._splash_score(
                        grid, u, ec, enemies, own_units + allies) <= 0:
                    continue
                dmg = power(u)
                if u["type"] == "Bomber" and e["type"] in BUILDING_STATS:
                    dmg *= 4
                actions.append(AttackAction(unit_id=u["id"], target=ec))
                used.add(u["id"])
                pending[e["id"]] = pending.get(e["id"], 0) + dmg
                need -= dmg

        # 2. leftovers shoot the best thing in range (threat or not)
        for u in fighters:
            if u["id"] in used:
                continue
            uc = HexCoord(u["q"], u["r"])
            best, best_v = None, 0.0
            for e in enemies:
                ec = HexCoord(e["q"], e["r"])
                if not 0 < grid.distance(uc, ec) <= u["attack_range"]:
                    continue
                v = TYPE_VALUE.get(e["type"], 30) + (20 if e["hp"] <= power(u) else 0)
                if u["type"] == "Bomber" and e["type"] in BUILDING_STATS:
                    v *= 3  # bombers deal 4x to buildings — that IS their job
                if u["type"] == "Artillery":
                    v = self._splash_score(grid, u, ec, enemies, own_units + allies)
                if v > best_v:
                    best, best_v = ec, v
            if best is not None:
                actions.append(AttackAction(unit_id=u["id"], target=best))
                used.add(u["id"])

        # 3. movement: kite, retreat, engage, garrison
        enemy_coords = [HexCoord(e["q"], e["r"]) for e in enemies]
        home_c = HexCoord(*home)
        posts = sorted((HexCoord(b["q"], b["r"]) for b in own_blds
                        if b["type"] == "Base" and b.get("is_complete")),
                       key=_key) or [home_c]

        def nearest_enemy_dist(c: HexCoord) -> int:
            return min((grid.distance(c, ec) for ec in enemy_coords), default=99)

        for i, u in enumerate(own_units):
            u["_post"] = posts[i % len(posts)]  # spread garrison across bases

        # base-ring plugging: stand Infantry on every free tile adjacent to a
        # completed Base. A fully ringed Base cannot be touched by melee units
        # or Bombers (attack range 1) at all — only Artillery/Fighters reach it.
        strike_units: set = self.strike["units"] if self.strike else set()
        unit_at = {_key(u): u for u in own_units}
        pluggers = sorted((u for u in own_units if u["type"] == "Infantry"
                           and u["id"] not in strike_units),
                          key=lambda u: u["id"])
        assigned: set[str] = set()
        for post in posts:
            for slot in sorted(grid.neighbors(post), key=_key):
                sk = _key(slot)
                holder = unit_at.get(sk)
                if holder is not None and holder["type"] == "Infantry":
                    holder["_plug"] = slot          # already in position
                    assigned.add(holder["id"])
                    continue
                if sk in claimed:
                    continue                        # building/enemy/other unit
                cands = [p for p in pluggers if p["id"] not in assigned
                         and "_plug" not in p
                         and grid.distance(HexCoord(p["q"], p["r"]), slot) <= 8]
                if not cands:
                    continue
                best = min(cands, key=lambda p: (
                    grid.distance(HexCoord(p["q"], p["r"]), slot), p["id"]))
                best["_plug"] = slot
                assigned.add(best["id"])

        for u in own_units:
            uc = HexCoord(u["q"], u["r"])
            mr = u.get("movement_range", 0)
            if mr < 1:
                continue
            hurt = u["hp"] < u["max_hp"] * RETREAT_HP_FRAC
            fragile = u["type"] in ("Artillery", "Scout", "Medic")
            danger = nearest_enemy_dist(uc)

            post = u.get("_post", home_c)
            in_strike = u["id"] in strike_units
            if in_strike and hurt:
                self.strike["units"].discard(u["id"])  # wounded: go home
                in_strike = False
            if "_plug" in u:
                slot = u["_plug"]
                if uc == slot:
                    claimed.add(_key(uc))           # hold the wall
                    continue
                step = self._path_toward(grid, uc, mr, slot, claimed)
                if step:
                    actions.append(MoveAction(unit_id=u["id"], path=step))
                    claimed.add(_key(step[-1]))
                else:
                    claimed.add(_key(uc))
                continue
            if (hurt and danger <= 3) or (fragile and danger <= 2) or (
                    u["type"] == "Scout" and danger <= 3):
                step = self._flee_step(grid, uc, mr, enemy_coords, post, claimed)
            elif in_strike:
                tc = HexCoord(*self.strike["coord"])
                step = None if grid.distance(uc, tc) <= u.get(
                    "attack_range", 1) else self._path_toward(
                        grid, uc, mr, tc, claimed)
            elif u["type"] == "Scout" and turn < 120 and not hurt:
                step = self._explore_step(grid, u, uc, claimed)
            elif u["type"] == "Scout":
                step = self._conceal_step(grid, u, uc, post, claimed)
            elif threats and u["type"] not in ("Medic", "Scout"):
                step = self._engage_step(grid, u, uc, threats, post, claimed)
            else:
                step = self._garrison_step(grid, u, uc, post, claimed)

            if step:
                actions.append(MoveAction(unit_id=u["id"], path=step))
                claimed.add(_key(step[-1]))
            else:
                claimed.add(_key(uc))
        return actions

    def _splash_score(self, grid, art, target: HexCoord, enemies, friends) -> float:
        """net value of an artillery shot at `target` (splash hits everyone)."""
        p = power = art.get("attack_power", 60)
        if self.terrain.get(_key(art)) == "elevated":
            power = int(p * 1.25)
        score = 0.0
        epos = {(e["q"], e["r"]): e for e in enemies}
        fpos = {(f["q"], f["r"]): f for f in friends}
        tk = _key(target)
        if tk in epos:
            e = epos[tk]
            score += TYPE_VALUE.get(e["type"], 30) + (25 if e["hp"] <= power else 0)
        for c in grid.ring(target, 1):
            ck = _key(c)
            if ck in epos:
                score += 0.5 * TYPE_VALUE.get(epos[ck]["type"], 30)
            if ck in fpos:
                score -= 1.2 * TYPE_VALUE.get(fpos[ck]["type"], 30)
        return score

    # ── movement helpers (every move = full multi-step path within budget) ────

    def _step_cost(self, c: HexCoord) -> int:
        t = self.terrain.get(_key(c))
        if t == "difficult":
            return 2
        if t is None:
            return 2  # unknown terrain: assume the worst so moves never bounce
        return 1

    def _path_toward(self, grid, uc: HexCoord, mr: int, goal: HexCoord,
                     claimed) -> list[HexCoord] | None:
        """A* path toward goal, truncated to this turn's movement budget.

        Budget uses conservative per-step costs (unknown terrain = 2) so the
        engine never rejects the move for exceeding the unit's points.
        """
        goal = grid.wrap(goal)
        if uc == goal:
            return None
        full = grid.shortest_path(uc, goal, movement_cost_fn=self._move_costs)
        if not full or len(full) < 2:
            return None
        path, budget = [uc], mr
        for step in full[1:]:
            cost = self._step_cost(step)
            if cost > budget:
                break
            path.append(step)
            budget -= cost
        # back off the path until the landing tile is unclaimed
        while len(path) > 1 and _key(path[-1]) in claimed:
            path.pop()
        return path if len(path) > 1 else None

    def _engage_step(self, grid, u, uc, threats, home_c, claimed):
        mr = u["movement_range"]
        for e in threats:
            ec = HexCoord(e["q"], e["r"])
            if grid.distance(uc, ec) <= u.get("attack_range", 1):
                return None  # already in range; stand and shoot
            if grid.distance(ec, home_c) > CHASE_LIMIT:
                continue
            return self._path_toward(grid, uc, mr, ec, claimed)
        return self._garrison_step(grid, u, uc, home_c, claimed)

    def _flee_step(self, grid, uc, mr, enemy_coords, home_c, claimed):
        best, best_s = None, None
        for n in grid.neighbors(uc):
            if _key(n) in claimed or self._step_cost(n) > mr:
                continue
            d = min((grid.distance(n, ec) for ec in enemy_coords), default=99)
            s = (d, -grid.distance(n, home_c), _key(n))
            if best_s is None or s > best_s:
                best, best_s = n, s
        return [uc, best] if best else None

    def _garrison_step(self, grid, u, uc, home_c, claimed):
        d = grid.distance(uc, home_c)
        ideal = 1 if u["type"] in ("Artillery", "Medic") else 2
        if d <= ideal + 1:
            return None
        return self._path_toward(grid, uc, u["movement_range"], home_c, claimed)

    def _conceal_step(self, grid, u, uc, post, claimed):
        """Park the scout on a concealment tile near home: a Scout inside
        concealment is INVISIBLE to enemies even when they see the tile —
        a free, unkillable early-warning post."""
        if (self.terrain.get(_key(uc)) == "concealment"
                and grid.distance(uc, post) <= 9):
            return None  # already hidden on watch
        best = None
        for k, t in self.terrain.items():
            if t != "concealment" or k in claimed:
                continue
            c = HexCoord(*k)
            if grid.distance(c, post) > 9:
                continue
            score = (grid.distance(uc, c), k)
            if best is None or score < best[0]:
                best = (score, c)
        if best is None:
            return self._garrison_step(grid, u, uc, post, claimed)
        return self._path_toward(grid, uc, u["movement_range"], best[1], claimed)

    def _explore_step(self, grid, u, uc, claimed):
        from engine.hex_grid import _DIRECTIONS
        if self.last_turn % 12 == 0:
            self.scout_heading = (self.scout_heading + 1) % 6
        goal = grid.wrap(HexCoord(
            uc.q + _DIRECTIONS[self.scout_heading].q * 5,
            uc.r + _DIRECTIONS[self.scout_heading].r * 5))
        return self._path_toward(grid, uc, u["movement_range"], goal, claimed)

    # ── construction ──────────────────────────────────────────────────────────

    def _construction(self, grid, obs, gold, turn, own_blds, complete,
                      enemies, occupied, visible, claimed) -> tuple[int, list]:
        actions: list = []
        count = {t: 0 for t in BUILDING_STATS}
        for b in own_blds:
            count[b["type"]] += 1

        def free_neighbours(coord: HexCoord) -> list[HexCoord]:
            return [n for n in grid.neighbors(coord)
                    if _key(n) not in occupied and _key(n) not in claimed
                    and _key(n) in visible]

        def adjacent_spot(prefer_rich: bool) -> HexCoord | None:
            cands = []
            for b in sorted(complete, key=lambda x: x["id"]):
                bc = HexCoord(b["q"], b["r"])
                for n in free_neighbours(bc):
                    rich = self.terrain.get(_key(n)) == "rich_resource"
                    if prefer_rich and not rich:
                        continue
                    # never wall a production building down to <2 exits
                    ok = all(
                        len([x for x in free_neighbours(HexCoord(p["q"], p["r"]))
                             if _key(x) != _key(n)]) >= 2
                        for p in complete if p["type"] in _PRODUCTION
                        and grid.distance(HexCoord(p["q"], p["r"]), n) <= 1)
                    if ok:
                        cands.append((not rich, _key(n), n))
            if not cands:
                return None
            cands.sort()
            return cands[0][2]

        def base_spot() -> HexCoord | None:
            base_coords = [HexCoord(b["q"], b["r"]) for b in own_blds
                           if b["type"] == "Base"]
            enemy_coords = [HexCoord(e["q"], e["r"]) for e in enemies]
            best, best_s = None, None
            for tk in sorted(visible):
                if tk in occupied or tk in claimed:
                    continue
                c = HexCoord(*tk)
                de = min((grid.distance(c, ec) for ec in enemy_coords), default=12)
                db = min((grid.distance(c, bc) for bc in base_coords), default=0)
                if de < 3 or db < 3:
                    continue
                rich = self.terrain.get(tk) == "rich_resource"
                s = ((50 if rich else 0) + 3 * min(de, 10) + 2 * min(db, 6), tk)
                if best_s is None or s > best_s:
                    best, best_s = c, s
            return best

        def build(btype: str, spot: HexCoord | None) -> bool:
            nonlocal gold
            cost = BUILDING_STATS[btype].gold_cost
            if spot is None or gold < cost:
                return False
            actions.append(ConstructBuildingAction(building_type=btype, coord=spot))
            claimed.add(_key(spot))
            gold -= cost
            return True

        if count["Barracks"] == 0:
            build("Barracks", adjacent_spot(prefer_rich=False))
        if gold >= 200 and count["Mine"] < 8:
            build("Mine", adjacent_spot(prefer_rich=True))
        if count["Base"] < 2 and turn >= 6 and gold >= 300:
            build("Base", base_spot())
        if count["Mine"] < 2 and gold >= 200:
            build("Mine", adjacent_spot(prefer_rich=False))
        if count["Factory"] == 0 and turn >= 10 and gold >= 300:
            build("Factory", adjacent_spot(prefer_rich=False))
        if count["Mine"] < 4 and gold >= 300:
            build("Mine", adjacent_spot(prefer_rich=False))
        if count["Base"] < 3 and gold >= 600:
            build("Base", base_spot())
        if count["Barracks"] < 2 and gold >= 400:
            build("Barracks", adjacent_spot(prefer_rich=False))
        if count["Airbase"] == 0 and turn >= 25 and gold >= 800:
            build("Airbase", adjacent_spot(prefer_rich=False))
        if count["Mine"] < 8 and gold >= 500:
            build("Mine", adjacent_spot(prefer_rich=False))
        if count["Base"] < 5 and gold >= 900:
            build("Base", base_spot())
        # gold overflow: keep converting cash into redundancy + throughput
        if gold >= 1500 and count["Mine"] < 12:
            build("Mine", adjacent_spot(prefer_rich=False))
        if gold >= 2000 and count["Base"] < 8:
            build("Base", base_spot())
        if gold >= 2500 and count["Barracks"] < 3:
            build("Barracks", adjacent_spot(prefer_rich=False))
        if gold >= 3000 and count["Factory"] < 2:
            build("Factory", adjacent_spot(prefer_rich=False))
        if gold >= 4000 and count["Mine"] < 16:
            build("Mine", adjacent_spot(prefer_rich=False))
        if gold >= 5000 and count["Base"] < 12:
            build("Base", base_spot())
        if gold >= 6000 and count["Barracks"] < 4:
            build("Barracks", adjacent_spot(prefer_rich=False))
        if gold >= 6000 and count["Factory"] < 3:
            build("Factory", adjacent_spot(prefer_rich=False))
        return gold, actions

    # ── production ────────────────────────────────────────────────────────────

    def _production(self, grid, gold, turn, own_units, complete, enemies,
                    home, claimed) -> list:
        actions: list = []
        army = {t: 0 for t in UNIT_STATS}
        for u in own_units:
            army[u["type"]] += 1
        for _d, t, _b in self.pending_units:
            army[t] += 1
        total = sum(army.values())
        max_army = MAX_ARMY + (12 if gold > 1500 else 0) + (
            12 if gold > 3000 else 0)
        n_threats = len(enemies)

        wants: list[str] = []
        inf_target = min(4 + n_threats, 14)
        art_target = min(3 + n_threats // 3, 6)
        tank_target = min(2 + n_threats // 3, 6) if turn >= 15 else 0
        fighter_target = 2
        if getattr(self, "treaty_breaking", False):
            # war imminent: surge everything before it starts
            inf_target, art_target = 14, 6
            tank_target, fighter_target = 6, 4
        if army["Infantry"] < inf_target:
            wants += ["Infantry"] * (inf_target - army["Infantry"])
        if army["Scout"] < 1 and turn < 100 and army["Infantry"] >= 2:
            wants.append("Scout")
        if army["Medic"] < 1 and army["Infantry"] >= 4:
            wants.append("Medic")
        if army["Medic"] < 2 and total >= 20:
            wants.append("Medic")
        if army["Artillery"] < art_target:
            wants += ["Artillery"] * (art_target - army["Artillery"])
        if army["Tank"] < tank_target:
            wants += ["Tank"] * (tank_target - army["Tank"])
        if army["Fighter"] < fighter_target:
            wants += ["Fighter"] * (fighter_target - army["Fighter"])
        aggro = max(self.aggression.values(), default=0.0)
        if army["Bomber"] < 2 and (self.strike or aggro >= self.AGGRO_THRESHOLD):
            wants += ["Bomber"] * (2 - army["Bomber"])  # base-killers for strikes
        if gold > 800:  # late-game overflow: heavier units
            wants += ["Fighter", "Tank", "Artillery"]
        if gold > 2000:
            wants += ["Fighter", "Tank", "Artillery", "Tank", "Artillery"]

        producers = {
            t: sorted((b for b in complete if b["type"] == bt), key=lambda b: b["id"])
            for bt, types in _PRODUCTION.items() for t in types
        }
        orders_per_bld: dict[str, int] = {}
        home_c = HexCoord(*home)

        for want in wants:
            if total >= max_army:
                break
            cost = UNIT_STATS[want].gold_cost
            if gold < cost:
                continue
            for b in producers.get(want, []):
                if orders_per_bld.get(b["id"], 0) >= 2:
                    continue
                bc = HexCoord(b["q"], b["r"])
                spots = sorted(
                    (n for n in grid.neighbors(bc) if _key(n) not in claimed),
                    key=lambda n: (grid.distance(n, home_c), _key(n)))
                if not spots:
                    continue
                actions.append(ProduceUnitAction(
                    building_id=b["id"], unit_type=want, target=spots[0]))
                claimed.add(_key(spots[0]))
                orders_per_bld[b["id"]] = orders_per_bld.get(b["id"], 0) + 1
                gold -= cost
                total += 1
                self.pending_units.append(
                    (turn + UNIT_STATS[want].build_turns + 1, want,
                     (b["q"], b["r"])))
                break
        return actions

    # ── misc ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _home(grid, bases, own_blds) -> tuple[int, int]:
        if bases:
            done = [b for b in bases if b.get("is_complete")]
            b = sorted(done or bases, key=lambda x: x["id"])[0]
            return (b["q"], b["r"])
        if own_blds:
            b = sorted(own_blds, key=lambda x: x["id"])[0]
            return (b["q"], b["r"])
        return (0, 0)
