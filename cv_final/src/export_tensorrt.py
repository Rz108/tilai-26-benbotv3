"""Export ensemble .pt models to TensorRT .engine for fast inference.

Builds GPU-specific FP16 engines. The .engine file is NOT portable across
GPUs / TensorRT versions — re-run on every deployment target.

By default exports the two production ensemble weights at the resolution
they were trained at (640). Run once per machine; cv_manager.py auto-prefers
.engine over .pt.

    python cv/src/export_tensorrt.py                    # default: ensemble pair @ 640
    python cv/src/export_tensorrt.py --only yolo12x     # filter by substring
    python cv/src/export_tensorrt.py --imgsz 1088 1920  # different res
    python cv/src/export_tensorrt.py --all              # export every .pt in models/
"""

import argparse
import glob
from pathlib import Path

from ultralytics import YOLO

MODELS_DIR = Path(__file__).resolve().parent / "models"

# The two weights actually used by the current cv_manager.py ensemble.
# Other .pt files in models/ (yolo10x_baseline, yolo11x_v2, etc.) are
# previous baselines kept for reference; we don't waste compute exporting
# them unless --all is passed.
PROD_MODELS = ["yolo26x_rfs.pt", "yolo12x_noiseK2.pt"]


def export(pt_path: Path, imgsz: tuple[int, int]) -> None:
    out = pt_path.with_suffix(".engine")
    if out.exists():
        print(f"  [skip] {out.name} already exists (delete to rebuild)")
        return
    print(f"Exporting {pt_path.name} -> TensorRT engine @ imgsz={imgsz} ...")
    YOLO(str(pt_path)).export(
        format="engine",
        imgsz=imgsz,
        device=0,
        half=True,
        nms=False,           # ultralytics applies NMS in postprocess
    )
    print(f"  done: {out}")


def parse_imgsz(vals):
    if len(vals) == 1:
        return (vals[0], vals[0])
    if len(vals) == 2:
        return (vals[0], vals[1])
    raise SystemExit("--imgsz takes 1 or 2 integers")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgsz", type=int, nargs="+", default=[960],
                    help="Inference resolution (H W). Default 960 — MUST match "
                         "CVManager.imgsz in cv_manager.py (eval@960 > train-res "
                         "640 on noisy val). A mismatched engine fails to load.")
    ap.add_argument("--all", action="store_true",
                    help="Export every .pt in models/ (default: only PROD_MODELS).")
    ap.add_argument("--only", default=None,
                    help="Substring filter on filename.")
    args = ap.parse_args()
    imgsz = parse_imgsz(args.imgsz)

    if args.all:
        targets = [Path(p) for p in sorted(glob.glob(str(MODELS_DIR / "*.pt")))]
    else:
        targets = [MODELS_DIR / name for name in PROD_MODELS]

    if args.only is not None:
        targets = [p for p in targets if args.only in p.name]

    targets = [p for p in targets if p.is_file()]
    if not targets:
        raise SystemExit(f"No .pt models matched. MODELS_DIR={MODELS_DIR}")

    print(f"Exporting {len(targets)} model(s) @ imgsz={imgsz}:")
    for p in targets:
        print(f"  - {p.name}")
    print()
    for p in targets:
        export(p, imgsz)
    print("\nAll exports complete. cv_manager.py will prefer .engine files.")


if __name__ == "__main__":
    main()
