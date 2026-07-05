"""Fast in-process test: AlgoAgent (player-0) vs 19 RandomAgents, no docker/HTTP.

Usage: python3 local_run.py [seed] [turns]
Prints survival result + simple stats. Mirrors eval_harness.py's scenario.
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys

sys.path.insert(0, "server/src")

from engine.actions import ActionPayload  # noqa: E402
from game_runner import GameConfig, GameRunner, PlayerRegistration  # noqa: E402
from schemas.observation import build_observation  # noqa: E402
from baseline_random import RandomAgent  # noqa: E402

# load the participant agent against the server's engine (identical mirror)
import os


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, f"participant/src/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


AlgoAgent = _load("algo_agent").AlgoAgent
if os.environ.get("AGENT") == "llm":
    _load("llm")
    Agent = _load("llm_agent").LLMAgent
else:
    Agent = AlgoAgent

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 67
TURNS = int(sys.argv[2]) if len(sys.argv) > 2 else 300
MIX = sys.argv[3] if len(sys.argv) > 3 else "random"  # random|rush|bomber|mixed


class LocalRunner(GameRunner):
    def __init__(self, regs, config, actors):
        super().__init__(regs, config)
        self.actors = actors

    async def _collect_actions(self, player_urls):
        state = self.state
        alive = [pid for pid in player_urls if state.players[pid].alive]
        out = {}
        for pid in alive:
            obs = build_observation(
                state, pid, self.diplomacy, self.chat_log, self.config.max_turns)
            try:
                payload = await self.actors[pid].decide(obs)
            except Exception as exc:
                print(f"  !! {pid} crashed turn {state.turn_number}: {exc!r}")
                payload = None
            if payload is None:
                payload = ActionPayload(
                    player_id=pid, turn_number=state.turn_number, actions=[])
            out[pid] = payload
        return out


def main() -> None:
    regs = [PlayerRegistration("player-0", "player-0", "local://me")]
    regs += [PlayerRegistration(f"player-{i}", f"player-{i}", "local://opp")
             for i in range(1, 20)]
    actors = {"player-0": Agent()}
    sys.path.insert(0, ".")
    from strong_bots import RushBot, BomberBot
    mixes = {
        "random": [RandomAgent] * 19,
        "rush": [RushBot] * 6 + [RandomAgent] * 13,
        "bomber": [BomberBot] * 6 + [RandomAgent] * 13,
        "mixed": [RushBot] * 6 + [BomberBot] * 6 + [RandomAgent] * 7,
        "hard": [RushBot] * 10 + [BomberBot] * 9,
    }
    for i, cls in enumerate(mixes[MIX], start=1):
        actors[f"player-{i}"] = cls()

    config = GameConfig(seed=SEED, map_width=35, map_height=30,
                        max_turns=TURNS, response_timeout=10.0)
    runner = LocalRunner(regs, config, actors)
    runner.initialise()
    asyncio.run(runner.run())

    st = runner.state
    me = st.players["player-0"]
    survivors = [p.id for p in st.alive_players()]
    n_units = len(st.units_for("player-0"))
    n_blds = len(st.buildings_for("player-0"))
    bases = st.count_bases("player-0")
    print(f"\nseed={SEED} turns={st.turn_number}/{TURNS}")
    print(f"RESULT: {'PASS' if me.alive else 'FAIL'}  "
          f"(alive={me.alive}, bases={bases}, units={n_units}, "
          f"buildings={n_blds}, gold={me.resources.to_dict().get('gold')})")
    print(f"survivors ({len(survivors)}): {sorted(survivors)}")


if __name__ == "__main__":
    main()
