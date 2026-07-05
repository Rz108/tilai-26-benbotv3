"""Manages the CV model — WBF ensemble of two proven v1 detectors.

Why a 2-model WBF ensemble (validated on noisy val 2026-05-26):
  - 26x_RFS  (yolo26x trained with RFS oversampling, blind ~0.425 solo)
  - 12x_nK2  (yolo12x trained with RFS + offline K=2 noise expansion,
              blind ~0.475 solo — the prior best)
  - WBF[1,1] over both: noisy mAP50-95 0.7452 vs 12x_nK2 solo 0.7304
    (+0.0148). Projected blind gain ~+0.015 → ~0.49 vs the 0.475 solo
    baseline. See wbf_26x_12x_eval.txt.
  - Weighting barely matters: [1,1] / [1,2] / [2,1] all within 0.002
    mAP50-95. [1,1] picked for simplicity.
  - The two models share architecture (YOLO) but differ in size + training
    recipe enough for their failure modes to decorrelate, which is what
    WBF needs to add positive value. The earlier yolo26x+RT-DETR WBF
    failed because RT-DETR was undertrained on the noisy distribution and
    pulled the ensemble down. This pair are both strong.

Settings locked to what the eval used:
  - imgsz=960 — both models trained at 640, but eval@960 beats 640 on the
    noisy val for every config (WBF 0.9088->0.9220 mAP50). 1280 OVERSHOOTS
    (0.888, worse) — 960 is the verified sweet spot, do NOT go higher.
  - conf=0.001 — COCO AP integrates the full PR curve; higher thresholds
    discard recall.
  - WBF iou_thr=0.55, skip_box_thr=0.001 — matches eval that produced +0.0148.
  - use_sahi=False, use_tta=False, preprocess=False — confirmed-or-neutral
    additions only. Memory: CLAHE/unsharp HURT, SAHI/TTA can be added later
    if a real eval confirms further gain.

Output is the challenge format: list of {"bbox":[x,y,w,h], "category_id":id,
"score":float}, ordered by confidence (the harness reads `score`).
"""

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from ensemble import DetectorEnsemble, YOLOModel

_SRC_DIR    = Path(__file__).resolve().parent
_MODELS_DIR = _SRC_DIR / "models"


class CVManager:
    def __init__(self):
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.imgsz  = 960                  # eval @960 beats train-res 640: WBF
                                           # ensemble 0.9088->0.9220 mAP50 on
                                           # noisy val (+0.0132), ~7ms/img. MUST
                                           # match export_tensorrt.py / startup.sh
                                           # engine build res or the .engine load
                                           # fails (fixed-shape). See startup.sh.
        self.conf   = 0.001                # per-model raw conf (full PR curve)
        self.iou    = 0.7                  # per-model NMS iou (inert for v10 head)
        self.wbf_iou      = 0.55           # WBF box-merge iou (matches eval)
        self.wbf_skip_box = 0.001          # WBF min-conf gate (keeps all)
        self.final_conf   = 0.001          # output gate; keep PR curve intact

        # Prefer TensorRT .engine (FP16, ~3× faster) when present; fall
        # back to .pt for the first run before export_tensorrt.py has built
        # the engines on this machine.
        def _weights(stem: str) -> Path:
            for ext in (".engine", ".pt"):
                p = _MODELS_DIR / f"{stem}{ext}"
                if p.is_file():
                    return p
            raise FileNotFoundError(
                f"No weights for {stem} (looked for .engine then .pt) "
                f"in {_MODELS_DIR}")

        rfs26x_pt  = _weights("yolo26x_rfs")
        nk2_12x_pt = _weights("yolo12x_noiseK2")
        print(f"Loading ensemble weights:\n  {rfs26x_pt.name}\n  {nk2_12x_pt.name}")

        # imgsz=self.imgsz (960) — square inference above the 640 train res;
        # the per-model wrapper handles letterbox internally.
        rfs26x = YOLOModel(
            str(rfs26x_pt), imgsz=self.imgsz, half=True,
            conf=self.conf, iou=self.iou, device=self.device, tta=False,
        )
        nk2_12x = YOLOModel(
            str(nk2_12x_pt), imgsz=self.imgsz, half=True,
            conf=self.conf, iou=self.iou, device=self.device, tta=False,
        )

        self.ensemble = DetectorEnsemble(
            models        = [rfs26x, nk2_12x],
            model_weights = [1, 1],         # equal — eval showed weighting was noise
            iou_thr       = self.wbf_iou,
            skip_box_thr  = self.wbf_skip_box,
            use_sahi      = False,          # not verified — keep off until eval shows gain
            use_tta       = False,          # ditto; +0.005-0.01 if added, costs 3× latency
            preprocess    = False,          # CLAHE/unsharp confirmed HURT
        )

        # Warm-up: one fake forward through both branches so first real
        # request doesn't pay JIT/allocator costs.
        try:
            dummy = np.zeros((1080, 1920, 3), dtype=np.uint8)
            self.ensemble(dummy, final_conf=self.final_conf, verbose=False)
            print("WBF ensemble warmed up (yolo26x_rfs + yolo12x_noiseK2)")
        except Exception as e:
            print(f"Warmup error (non-fatal): {e}")

    def cv(self, image: bytes) -> list[dict[str, Any]]:
        """Detect objects. Returns challenge-format dicts ordered by confidence.

        NO preprocessing: forced CLAHE/unsharp is a distribution shift that
        cost accuracy in earlier pipeline tests (memory: purification dead end).
        DetectorEnsemble already sorts confidence-desc and includes the `score`
        field that COCO ranks on.
        """
        img = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to decode image bytes")

        return self.ensemble(img, final_conf=self.final_conf, verbose=False)


if __name__ == "__main__":
    import time

    mgr = CVManager()
    val = _SRC_DIR.parent / "yolo_dataset" / "images" / "val"
    s = next(iter(val.glob("*.jpg")), None)
    if s:
        data = s.read_bytes()
        mgr.cv(data)  # warm
        t0 = time.perf_counter()
        d = mgr.cv(data)
        print(f"{s.name}: {len(d)} dets in {(time.perf_counter()-t0)*1000:.0f} ms")
        for x in d[:5]:
            print(x)
