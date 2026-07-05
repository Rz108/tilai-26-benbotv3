"""
purify.py
=========
Test-time input purification matched to the KNOWN blind-set corruption
distribution (eval_robust.make_noisy_val):

  always : heavy Albumentations — photometric + noise (gauss/ISO/mult/
           salt-pepper/pixel-dropout) + blur + 70% JPEG/downscale/posterize
           + 50% fog/rain/shadow/flare/snow/spatter
  50%    : ONE new_pipeline op — quantization / solarize / pixelation /
           lens distortion / chromatic_aberration / fft high-pass / mosaic /
           invisibility_cloak

What classical purification CAN recover well: additive/ISO/salt-pepper noise,
JPEG/quantization/posterize blockiness, mild blur, contrast/photometric shift.
What it largely CANNOT undo: solarize, fft high-pass, mosaic blocks,
invisibility-cloak masking, heavy downscale (information destroyed) — those are
the job of corruption-matched TRAINING (train_corrupt.py), not purification.
So purification targets the dominant, recoverable ~80%; presets below are
ordered noise→artifact→contrast→detail, which is the correct restoration order.

All ops: BGR uint8 HxWx3 in/out, deterministic, no bbox effect (pure
photometric). Tunable; `PRESETS` gives named starting points for tier1_sweep.
"""
from __future__ import annotations

import cv2
import numpy as np


# ── individual purifiers (each BGR uint8 -> BGR uint8) ───────────────────────

def nlmeans(img: np.ndarray, h: float = 7.0, hcolor: float = 7.0,
            template: int = 7, search: int = 21) -> np.ndarray:
    """Non-local-means colour denoise. Strong vs gaussian/ISO; the workhorse
    against the always-on noise stage. h ~ noise strength (5 mild, 10 heavy)."""
    return cv2.fastNlMeansDenoisingColored(img, None, h, hcolor, template, search)


def bilateral(img: np.ndarray, d: int = 5, sigma_color: float = 50.0,
              sigma_space: float = 50.0) -> np.ndarray:
    """Edge-preserving smoothing. Softens JPEG/quantization/posterize
    blockiness without nuking edges as hard as a gaussian."""
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)


def median(img: np.ndarray, k: int = 3) -> np.ndarray:
    """Median filter — best single tool vs salt-and-pepper / pixel-dropout."""
    return cv2.medianBlur(img, k)


def clahe(img: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    """Local contrast equalisation on L channel. Counters the photometric /
    brightness / gamma / tone-curve shift stage."""
    c = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    return cv2.cvtColor(cv2.merge([c.apply(l), a, b]), cv2.COLOR_LAB2BGR)


def gray_world_wb(img: np.ndarray) -> np.ndarray:
    """Gray-world white balance. Counters colour-cast from PlanckianJitter /
    white-balance / sepia-ish shifts and partially eases chromatic cast."""
    res = img.astype(np.float32)
    means = res.reshape(-1, 3).mean(0)
    g = means.mean()
    for c in range(3):
        if means[c] > 1e-6:
            res[..., c] *= g / means[c]
    return np.clip(res, 0, 255).astype(np.uint8)


def unsharp(img: np.ndarray, sigma: float = 1.0, amount: float = 0.8) -> np.ndarray:
    """Mild detail recovery AFTER denoise (denoise softens edges). Keep `amount`
    modest — aggressive sharpening re-amplifies residual noise and hurts small
    objects (drone/missile)."""
    blur = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)
    out  = cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)
    return np.clip(out, 0, 255).astype(np.uint8)


# ── composable purifier ──────────────────────────────────────────────────────

# step name -> (callable, default kwargs)
_STEPS = {
    "median":   (median,       {"k": 3}),
    "nlmeans":  (nlmeans,      {"h": 7.0, "hcolor": 7.0}),
    "bilateral":(bilateral,    {"d": 5, "sigma_color": 50.0, "sigma_space": 50.0}),
    "clahe":    (clahe,        {"clip": 2.0, "tile": 8}),
    "wb":       (gray_world_wb, {}),
    "unsharp":  (unsharp,      {"sigma": 1.0, "amount": 0.8}),
}


class Purifier:
    """Ordered pipeline of named steps. `steps` is a list of either a step
    name (use defaults) or (name, kwargs) to override. BGR uint8 in/out."""

    def __init__(self, steps: list):
        self.plan = []
        for s in steps:
            name, kw = (s, {}) if isinstance(s, str) else (s[0], dict(s[1]))
            if name not in _STEPS:
                raise KeyError(f"unknown purify step {name!r}; "
                               f"have {list(_STEPS)}")
            fn, defaults = _STEPS[name]
            merged = {**defaults, **kw}
            self.plan.append((name, fn, merged))

    def __call__(self, img: np.ndarray) -> np.ndarray:
        for _name, fn, kw in self.plan:
            img = fn(img, **kw)
        return img

    def __repr__(self):
        return "Purifier[" + " -> ".join(n for n, _, _ in self.plan) + "]"


# Named starting points for the sweep. Restoration order = noise -> artifact
# -> contrast -> detail. `none` is the control (== current no-purify number).
PRESETS: dict[str, list] = {
    "none":           [],
    "clahe_unsharp":  ["clahe", "unsharp"],                       # ~ current ensemble.py preprocessor
    "bilateral":      ["bilateral", "clahe"],
    "denoise":        ["nlmeans", "clahe"],
    "denoise_sharp":  ["nlmeans", "clahe", "unsharp"],
    "median_denoise": ["median", "nlmeans", "clahe"],
    "full":           ["median",
                       ("nlmeans", {"h": 9.0, "hcolor": 9.0}),
                       ("bilateral", {"d": 5}),
                       "clahe", "wb",
                       ("unsharp", {"amount": 0.6})],
    "denoise_light":  [("nlmeans", {"h": 4.0, "hcolor": 4.0}), "clahe"],
}


def get(name: str) -> Purifier:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; have {list(PRESETS)}")
    return Purifier(PRESETS[name])
