#!/bin/bash
# startup.sh
# =========
# Container entrypoint. Gets the uvicorn server HEALTHY FAST (on .pt), and only
# builds TensorRT engines when explicitly opted in — because a blocking engine
# build (~10-15 min at 960 on a T4) makes /health time out and the harness
# kills the container before it ever serves.
#
# TensorRT .engine files are GPU-arch + TRT-version specific. A 5080 (Blackwell,
# sm_120) engine will not load on a T4 (Turing, sm_75), so any .engine baked
# into the image is useless on the deploy GPU and must be discarded.
#
# Behaviour:
#   - Always clear baked-in (non-portable) .engine files so cv_manager uses .pt.
#   - Default: SKIP the blocking TRT build, launch uvicorn immediately. The
#     ensemble serves on .pt at imgsz 960 — accuracy is identical to the engine
#     (TRT only changes speed), just ~slower per image. Health passes in seconds.
#   - Opt-in: ENABLE_TRT_EXPORT=1 builds engines BEFORE serving (foreground).
#     Only set this if the harness warmup window tolerates a 10-15 min cold
#     start AND you've confirmed the T4 can build the 960 engines.
#
# Why .pt-by-default is safe: per-image latency budget on the blind comp is
# generous; T4 .pt inference of the 2-model ensemble @960 is well within it.

set -uo pipefail
cd /workspace

# Discard any .engine baked into the image (built on the wrong GPU/TRT). Also
# guarantees cv_manager._weights() — which picks .engine by file-existence — does
# not load a stale, undeserializable engine instead of falling back to .pt.
echo "[startup] clearing any pre-built (non-portable) .engine files..."
rm -f /workspace/models/*.engine || true

if [[ "${ENABLE_TRT_EXPORT:-0}" == "1" ]]; then
    echo "[startup] ENABLE_TRT_EXPORT=1 — building TensorRT engines for current GPU"
    echo "[startup] (blocking, ~10-15 min @960 on a T4; /health is DOWN until done)"
    nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>/dev/null || \
        echo "[startup] warn: nvidia-smi failed; export may still work via CUDA runtime"
    # --imgsz MUST match CVManager.imgsz (960). Engines are fixed-shape.
    if python export_tensorrt.py --imgsz 960 2>&1 | tee /tmp/export.log; then
        echo "[startup] engine export complete"
    else
        echo "[startup] WARNING: engine export failed — serving on .pt fallback"
        echo "[startup] --- export log tail ---"
        tail -20 /tmp/export.log || true
        echo "[startup] -------------------------"
        # Drop any half-written engine so .pt is used, not a broken engine.
        rm -f /workspace/models/*.engine || true
    fi
else
    echo "[startup] TRT export disabled (default) — serving on .pt @960 for fast health."
    echo "[startup] set ENABLE_TRT_EXPORT=1 to build engines (slow cold start)."
fi

echo "[startup] launching uvicorn..."
exec uvicorn cv_server:app --port 5002 --host 0.0.0.0
