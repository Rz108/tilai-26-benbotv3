# submit_v33_search — v33 + blast-escape search

Drop-in replacement for `submit_v33` (the 0.71-LB rule agent) with a **short-horizon
adversarial blast-escape search** added as a safety layer.

## What it adds
`search.py` runs a multi-tick (6-tick) BFS over the agent's own position/facing using
`WorldModel.future_danger_map` (a faithful port of the env blast dynamics). It is bolted
onto the END of `RuleAgent.act` and **overrides v33's action ONLY when**:
- v33's chosen action is *provably fatal* (no surviving continuation through the horizon), **and**
- a valid alternative action *does* survive.

Otherwise it defers to v33. By construction it can only **reduce deaths** — its floor is v33.
Wrapped in try/except so it can never crash the agent.

## Why
v33's planner is a greedy 1-ply expected-value scorer with no adversarial lookahead. The
search catches the case it misses: walking into an existing bomb's blast that detonates
before you can escape.

## Local evidence (in-env, vs a fixed rule field; NOT the LB)
- First pass: v33_search win 0.333 vs v33 0.220 (mismatched seeds)
- Matched 40-seed A/B: **v33_search win 0.200 vs v33 0.150**, rank 3.02 vs 3.08 (score ~even)
- Consistent small win-rate edge; safe-by-construction floor ≈ v33.
- Per-move overhead: **+10 ms** (mean 51 ms, p95 104 ms) — no timeout risk.

⚠️ No local proxy predicts the real LB — only a live submission adjudicates. This is a
low-risk candidate: downside bounded at ~v33 (0.71), small possible upside.

## Deploy
Code-only, self-contained (numpy + the rule modules + search.py). Drop-in like `submit_v33`,
or serve standalone:
```bash
pip install -r requirements.txt
uvicorn ae_server:app --port 5003 --host 0.0.0.0   # POST /ae, POST /reset, GET /health
```
