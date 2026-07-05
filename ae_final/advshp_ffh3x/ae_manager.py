"""Manages the AE model.

IMPORTANT: contest deployment sends `health`, `base_health`, `team_resources`
as bare *scalars* (e.g. `60.0`) — not the `[60.0]` list shown in the spec
docs. rule_agent.py indexes those keys with `[0]`, which crashes the request
handler on a TypeError. _to_obs() below coerces every scalar input into the
1-element list the agent expects.
"""

import numpy as np
from rule_agent import RuleAgent


def _as_list(v, default):
    """Coerce a scalar or numpy scalar into a 1-element list. Leaves lists /
    arrays untouched. Used for keys the contest may send either way."""
    if v is None:
        return list(default)
    if isinstance(v, (list, tuple)):
        return list(v)
    if isinstance(v, np.ndarray):
        if v.ndim == 0:
            return [float(v.item())]
        return v.tolist()
    if isinstance(v, (int, float, np.integer, np.floating)):
        return [float(v)]
    return list(v)


def _to_obs(raw: dict) -> dict:
    """Normalise observation (mix of legacy + contest deployment shapes) into
    what RuleAgent / WorldModel expect.

    Handles:
      - `viewcone` (old 2-D layout) -> agent_viewcone (7, 5, 25)
      - bare scalar health / base_health / team_resources -> 1-element list
      - missing keys -> safe defaults
    """
    obs = dict(raw)

    # ---- Viewcone ----
    if "agent_viewcone" in obs:
        obs["agent_viewcone"] = np.array(obs["agent_viewcone"], dtype=np.float32)
    elif "viewcone" in obs:
        vc = np.array(obs.pop("viewcone"), dtype=np.float32)
        if vc.ndim == 2 and vc.shape[0] == 35:
            vc = vc.reshape(7, 5, 25)
        obs["agent_viewcone"] = vc
    else:
        obs["agent_viewcone"] = np.zeros((7, 5, 25), dtype=np.float32)

    if "base_viewcone" in obs:
        obs["base_viewcone"] = np.array(obs["base_viewcone"], dtype=np.float32)
    else:
        # Contest spec is 5x5 (vision_radius=2). Old local default was 7x7 — we
        # only hit this when the key is entirely missing, so use the contest
        # shape since that's where the missing-key path matters.
        obs["base_viewcone"] = np.zeros((5, 5, 25), dtype=np.float32)

    # ---- Scalar / vector fields ----
    obs.setdefault("direction", 0)
    obs.setdefault("location", [0, 0])
    obs.setdefault("base_location", [0, 0])

    # legacy `scout` alias for frozen_ticks
    if "frozen_ticks" not in obs:
        obs["frozen_ticks"] = obs.pop("scout", 0)

    # Force list shape on the keys rule_agent dereferences with [0].
    obs["health"]         = _as_list(obs.get("health"),         [60.0])
    obs["base_health"]    = _as_list(obs.get("base_health"),    [100.0])
    obs["team_resources"] = _as_list(obs.get("team_resources"), [0.0])

    obs.setdefault("team_bombs", 3)
    obs.setdefault("action_mask", [1, 1, 1, 1, 1, 1])
    return obs


class AEManager:

    def __init__(self):
        self.agent = RuleAgent(grid_size=16)

    def ae(self, observation: dict) -> int:
        obs = _to_obs(observation)
        return int(self.agent.act(obs, "agent_0"))
