"""Stronger test opponents for hardening the participant agent.

RushBot      — Barracks + Factory fast, masses Tanks/Infantry, all-in attacks
               the nearest enemy building it has ever seen.
BomberBot    — teches to Airbase, sends Bombers (4x vs buildings) at enemy
               bases, Fighters as escort.
EcoTurtle    — mirror of our own strategy class: expands hard, defends, never
               attacks first. Good for testing the diplomacy/stalemate path.

These import from the server engine package (run with server/src on sys.path).
"""

from __future__ import annotations

from agent_base import PlayerAgent
from engine.actions import (
    ActionPayload,
    AttackAction,
    ConstructBuildingAction,
    MoveAction,
    ProduceUnitAction,
)
from engine.constants import BUILDING_STATS, UNIT_STATS
from engine.hex_grid import HexCoord, HexGrid


def _parse(obs, pid):
    units, blds, enemies, occ = [], [], [], set()
    for tile in obs.get("visible_tiles", []):
        for e in tile.get("entities", []):
            occ.add((e["q"], e["r"]))
            if e["owner_id"] == pid:
                (blds if e["type"] in BUILDING_STATS else units).append(e)
            else:
                enemies.append(e)
    units.sort(key=lambda e: e["id"])
    blds.sort(key=lambda e: e["id"])
    enemies.sort(key=lambda e: e["id"])
    return units, blds, enemies, occ


def _free_nb(grid, c, occ):
    for n in grid.neighbors(c):
        if (n.q, n.r) not in occ:
            return n
    return None


class _Bot(PlayerAgent):
    """shared combat/movement scaffolding"""

    def __init__(self):
        self.enemy_bld_memory: dict[str, tuple[int, int]] = {}

    def _combat(self, grid, units, enemies, occ, actions, prefer_buildings=False):
        for u in units:
            ar = u.get("attack_range", 0)
            if ar < 1:
                continue
            uc = HexCoord(u["q"], u["r"])
            cands = [e for e in enemies
                     if 0 < grid.distance(uc, HexCoord(e["q"], e["r"])) <= ar]
            if not cands:
                continue
            if prefer_buildings:
                cands.sort(key=lambda e: (e["type"] not in BUILDING_STATS, e["hp"]))
            else:
                cands.sort(key=lambda e: e["hp"])
            t = cands[0]
            actions.append(AttackAction(
                unit_id=u["id"], target=HexCoord(t["q"], t["r"])))

    def _advance(self, grid, units, goal, occ, actions, claimed):
        for u in units:
            mr = u.get("movement_range", 0)
            if mr < 1:
                continue
            uc = HexCoord(u["q"], u["r"])
            path, cur, budget = [uc], uc, mr
            while budget > 0:
                nbs = sorted(grid.neighbors(cur),
                             key=lambda n: (grid.distance(n, goal), (n.q, n.r)))
                step = None
                for n in nbs:
                    if grid.distance(n, goal) < grid.distance(cur, goal):
                        step = n
                        break
                if step is None:
                    break
                path.append(step)
                cur = step
                budget -= 1
            while len(path) > 1 and ((path[-1].q, path[-1].r) in claimed
                                     or (path[-1].q, path[-1].r) in occ):
                path.pop()
            if len(path) > 1:
                actions.append(MoveAction(unit_id=u["id"], path=path))
                claimed.add((path[-1].q, path[-1].r))


class RushBot(_Bot):
    """real economy (mines), dual Factory, masses Tank+Artillery, attacks in
    waves of 8+: a serious siege test for any turtle."""

    WAVE = 8

    def __init__(self):
        super().__init__()
        self.attacking = False

    async def decide(self, obs):
        pid = obs["player_id"]
        turn = obs.get("turn_number", 0)
        gold = obs.get("resources", {}).get("gold", 0)
        grid = HexGrid(obs.get("map_width", 35), obs.get("map_height", 30))
        units, blds, enemies, occ = _parse(obs, pid)
        for e in enemies:
            if e["type"] in BUILDING_STATS:
                self.enemy_bld_memory[e["id"]] = (e["q"], e["r"])
        actions = []
        complete = [b for b in blds if b.get("is_complete")]
        counts = {}
        for b in blds:
            counts[b["type"]] = counts.get(b["type"], 0) + 1
        home = HexCoord(blds[0]["q"], blds[0]["r"]) if blds else HexCoord(0, 0)

        def construct(btype):
            nonlocal gold
            cost = BUILDING_STATS[btype].gold_cost
            if gold < cost:
                return
            for anchor in complete:
                s = _free_nb(grid, HexCoord(anchor["q"], anchor["r"]), occ)
                if s:
                    actions.append(ConstructBuildingAction(building_type=btype, coord=s))
                    occ.add((s.q, s.r)); gold -= cost
                    return

        if counts.get("Mine", 0) < 2:
            construct("Mine")
        elif counts.get("Barracks", 0) < 1:
            construct("Barracks")
        elif counts.get("Factory", 0) < 2 and turn >= 6:
            construct("Factory")
        elif counts.get("Mine", 0) < 4 and gold >= 400:
            construct("Mine")

        for b in complete:
            prod = BUILDING_STATS[b["type"]].producible_unit_types
            for ut in ("Tank", "Artillery", "Infantry"):
                if ut not in prod:
                    continue
                cost = UNIT_STATS[ut].gold_cost
                if gold < cost or (ut == "Infantry" and gold > 400):
                    continue  # prefer saving for heavy units once economy is up
                s = _free_nb(grid, HexCoord(b["q"], b["r"]), occ)
                if s:
                    actions.append(ProduceUnitAction(
                        building_id=b["id"], unit_type=ut, target=s))
                    occ.add((s.q, s.r)); gold -= cost
                break

        self._combat(grid, units, enemies, occ, actions, prefer_buildings=True)

        army = [u for u in units if u.get("attack_range", 0) >= 1]
        if len(army) >= self.WAVE:
            self.attacking = True
        elif len(army) <= 2:
            self.attacking = False

        claimed = set()
        if self.attacking and self.enemy_bld_memory:
            goal = min((HexCoord(*c) for c in self.enemy_bld_memory.values()),
                       key=lambda c: (grid.distance(home, c), (c.q, c.r)))
            self._advance(grid, army, goal, occ, actions, claimed)
        elif not self.enemy_bld_memory:
            goal = grid.wrap(HexCoord(home.q + 6 + turn // 8, home.r + 4))
            self._advance(grid, army[:3], goal, occ, actions, claimed)
        # else: hold at home until the wave is ready
        return ActionPayload(player_id=pid, turn_number=turn, actions=actions)


class BomberBot(_Bot):
    """rushes Airbase, snipes enemy bases with Bombers"""

    async def decide(self, obs):
        pid = obs["player_id"]
        turn = obs.get("turn_number", 0)
        gold = obs.get("resources", {}).get("gold", 0)
        grid = HexGrid(obs.get("map_width", 35), obs.get("map_height", 30))
        units, blds, enemies, occ = _parse(obs, pid)
        for e in enemies:
            if e["type"] in BUILDING_STATS:
                self.enemy_bld_memory[e["id"]] = (e["q"], e["r"])
        actions = []
        complete = [b for b in blds if b.get("is_complete")]
        kinds = {b["type"] for b in blds}
        home = HexCoord(blds[0]["q"], blds[0]["r"]) if blds else HexCoord(0, 0)

        if "Mine" not in kinds and gold >= 200:
            s = _free_nb(grid, home, occ)
            if s:
                actions.append(ConstructBuildingAction(building_type="Mine", coord=s))
                occ.add((s.q, s.r)); gold -= 200
        elif "Airbase" not in kinds and gold >= 500:
            anchor = next((b for b in complete), None)
            if anchor:
                s = _free_nb(grid, HexCoord(anchor["q"], anchor["r"]), occ)
                if s:
                    actions.append(ConstructBuildingAction(building_type="Airbase", coord=s))
                    occ.add((s.q, s.r)); gold -= 500

        for b in complete:
            if b["type"] != "Airbase":
                continue
            for ut in ("Bomber", "Fighter"):
                cost = UNIT_STATS[ut].gold_cost
                if gold < cost:
                    continue
                s = _free_nb(grid, HexCoord(b["q"], b["r"]), occ)
                if s:
                    actions.append(ProduceUnitAction(
                        building_id=b["id"], unit_type=ut, target=s))
                    occ.add((s.q, s.r)); gold -= cost

        self._combat(grid, units, enemies, occ, actions, prefer_buildings=True)
        claimed = set()
        if self.enemy_bld_memory:
            goal = min((HexCoord(*c) for c in self.enemy_bld_memory.values()),
                       key=lambda c: (grid.distance(home, c), (c.q, c.r)))
        else:
            goal = grid.wrap(HexCoord(home.q - 8 - turn // 10, home.r - 5))
        self._advance(grid, units, goal, occ, actions, claimed)
        return ActionPayload(player_id=pid, turn_number=turn, actions=actions)
