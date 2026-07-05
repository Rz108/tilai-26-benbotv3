"""WBF ensemble of YOLO + RT-DETR models with SAHI, TTA, and preprocessing."""

from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import PIL
import torch
from ensemble_boxes import weighted_boxes_fusion
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from ultralytics import YOLO


# ── Inference Preprocessing ───────────────────────────────────────────────────

class InferencePreprocessor:
    """CLAHE + unsharp mask applied to BGR images before inference."""

    def __init__(self, clahe_clip: float = 2.0, clahe_tile: int = 8,
                 sharpen_sigma: float = 1.0, sharpen_amount: float = 1.2):
        self.clahe = cv2.createCLAHE(
            clipLimit=clahe_clip, tileGridSize=(clahe_tile, clahe_tile)
        )
        self.sharpen_sigma  = sharpen_sigma
        self.sharpen_amount = sharpen_amount

    def __call__(self, img: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = self.clahe.apply(l)
        img = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

        blur = cv2.GaussianBlur(img, (0, 0), sigmaX=self.sharpen_sigma)
        img  = cv2.addWeighted(
            img, 1.0 + self.sharpen_amount, blur, -self.sharpen_amount, 0
        )
        return np.clip(img, 0, 255).astype(np.uint8)


# ── Base model ────────────────────────────────────────────────────────────────

class BaseModel:
    def __init__(self, imgsz: Union[Tuple[int, int], int] = (1088, 1920),
                 half: bool = True, conf: float = 0.3, iou: float = 0.6,
                 device: Union[int, str] = 0):
        self.imgsz  = (imgsz, imgsz) if isinstance(imgsz, int) else tuple(imgsz)
        self.half   = half
        self.conf   = conf
        self.iou    = iou
        self.device = device


# ── YOLO wrapper ──────────────────────────────────────────────────────────────

class YOLOModel(BaseModel):
    """Full-image YOLO with optional SAHI sliced inference."""

    def __init__(self, model_path: str,
                 imgsz: Union[Tuple[int, int], int] = (1088, 1920),
                 half: bool = True, conf: float = 0.3, iou: float = 0.6,
                 device: Union[int, str] = 0, tta: bool = False):
        super().__init__(imgsz, half, conf, iou, device)
        self._model_path = model_path
        self.model = YOLO(model_path, task="detect")
        self.tta   = tta
        self._sahi_model: Optional[AutoDetectionModel] = None

        try:
            dummy = np.zeros((*self.imgsz, 3), dtype=np.uint8)
            self.model(dummy, imgsz=self.imgsz, half=self.half,
                       device=self.device, verbose=False)
            print(f"Warmed up: {model_path}")
        except Exception as e:
            print(f"Warm-up error ({model_path}): {e}")

    def __call__(self, image: Union[PIL.Image.Image, np.ndarray], verbose: bool = False):
        results = self.model.predict(
            image, imgsz=self.imgsz, half=self.half,
            conf=self.conf, iou=self.iou,
            device=self.device, verbose=verbose, augment=self.tta,
        )
        return results[0].boxes.xyxyn, results[0].boxes.conf, results[0].boxes.cls

    def _get_sahi_model(self, sahi_conf: float = 0.05) -> AutoDetectionModel:
        if self._sahi_model is None:
            device_str = (f"cuda:{self.device}"
                          if isinstance(self.device, int) else str(self.device))
            self._sahi_model = AutoDetectionModel.from_pretrained(
                model_type="ultralytics",
                model_path=self._model_path,
                confidence_threshold=sahi_conf,
                device=device_str,
            )
        return self._sahi_model

    def run_sahi(self, image: np.ndarray,
                 slice_height: int = 960, slice_width: int = 960,
                 overlap_ratio: float = 0.3, sahi_conf: float = 0.05
                 ) -> Tuple[list, list, list]:
        H, W = image.shape[:2]
        pil  = PIL.Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        result = get_sliced_prediction(
            pil, self._get_sahi_model(sahi_conf),
            slice_height=slice_height, slice_width=slice_width,
            overlap_height_ratio=overlap_ratio, overlap_width_ratio=overlap_ratio,
            postprocess_type="NMM", postprocess_match_metric="IOU",
            postprocess_match_threshold=0.3, postprocess_class_agnostic=False,
            verbose=0,
        )
        xyxyn, confs, classes = [], [], []
        for det in result.object_prediction_list:
            x1, y1, x2, y2 = det.bbox.to_xyxy()
            xyxyn.append([x1 / W, y1 / H, x2 / W, y2 / H])
            confs.append(det.score.value)
            classes.append(det.category.id)
        return xyxyn, confs, classes


# ── RT-DETR wrapper (transformer diversity, no extra install needed) ──────────

class RTDETRModel(BaseModel):
    """RT-DETR via ultralytics — adds transformer feature diversity to WBF."""

    def __init__(self, model_path: str = "rtdetr-l.pt",
                 resolution: int = 560, conf: float = 0.05,
                 device: Union[int, str] = 0):
        super().__init__(imgsz=resolution, half=False, conf=conf, iou=0.6, device=device)
        from ultralytics import RTDETR
        self._device_str = (f"cuda:{device}"
                            if isinstance(device, int) else str(device))
        self._model = RTDETR(model_path)
        try:
            dummy = np.zeros((resolution, resolution, 3), dtype=np.uint8)
            self._model.predict(dummy, device=self._device_str,
                                conf=conf, verbose=False)
            print(f"Warmed up: {model_path}")
        except Exception as e:
            print(f"Warm-up error ({model_path}): {e}")

    def __call__(self, image: Union[PIL.Image.Image, np.ndarray], verbose: bool = False):
        results = self._model.predict(
            image, device=self._device_str, conf=self.conf, verbose=verbose
        )
        return results[0].boxes.xyxyn, results[0].boxes.conf, results[0].boxes.cls

    def run_sahi(self, *args, **kwargs) -> Tuple[list, list, list]:
        return [], [], []   # transformers handle multi-scale natively


# ── WBF ensemble ──────────────────────────────────────────────────────────────

class DetectorEnsemble:
    """WBF ensemble of YOLO + optional transformer models with TTA support."""

    def __init__(self, models: List[BaseModel], model_weights: List[int],
                 iou_thr: float = 0.4, skip_box_thr: float = 0.10,
                 use_sahi: bool = True, sahi_slice_size: int = 960,
                 sahi_overlap: float = 0.3, sahi_conf: float = 0.05,
                 use_tta: bool = False,
                 preprocess: bool = True,
                 clahe_clip: float = 2.0, sharpen_amount: float = 1.2,
                 cls_conf_overrides: Optional[Dict[int, float]] = None):
        """
        Args:
            cls_conf_overrides: per-class final_conf override, e.g. {2: 0.15}
                lowers the threshold for class 2 (rare class) at output time.
            use_tta: if True, run inference on h-flip and v-flip variants and
                     fold them into the WBF pool (adds ~3× latency).
        """
        assert len(models) == len(model_weights)
        self.models             = models
        self.model_weights      = model_weights
        self.iou_thr            = iou_thr
        self.skip_box_thr       = skip_box_thr
        self.use_sahi           = use_sahi
        self.sahi_slice_size    = sahi_slice_size
        self.sahi_overlap       = sahi_overlap
        self.sahi_conf          = sahi_conf
        self.use_tta            = use_tta
        self.cls_conf_overrides = cls_conf_overrides or {}
        self.preprocessor       = (
            InferencePreprocessor(clahe_clip=clahe_clip, sharpen_amount=sharpen_amount)
            if preprocess else None
        )

    # ── internal helpers ──────────────────────────────────────────────────────

    def _collect(self, img_np: np.ndarray, verbose: bool,
                 weight_scale: float = 1.0) -> Tuple[list, list, list, list]:
        """Run all models on img_np; return (boxes, scores, labels, weights)."""
        boxes_list, scores_list, labels_list, weights_list = [], [], [], []
        for model, weight in zip(self.models, self.model_weights):
            xyxyn, conf, cls_ = model(img_np, verbose=verbose)
            boxes_list.append(xyxyn if isinstance(xyxyn, list) else xyxyn.tolist())
            scores_list.append(conf  if isinstance(conf,  list) else conf.tolist())
            labels_list.append(cls_  if isinstance(cls_,  list) else cls_.tolist())
            weights_list.append(weight * weight_scale)

        if self.use_sahi:
            for model, weight in zip(self.models, self.model_weights):
                if not isinstance(model, YOLOModel):
                    continue
                try:
                    sb, ss, sl = model.run_sahi(
                        img_np,
                        slice_height=self.sahi_slice_size,
                        slice_width=self.sahi_slice_size,
                        overlap_ratio=self.sahi_overlap,
                        sahi_conf=self.sahi_conf,
                    )
                    if ss:
                        boxes_list.append(sb)
                        scores_list.append(ss)
                        labels_list.append(sl)
                        weights_list.append(weight * weight_scale)
                except Exception as e:
                    print(f"SAHI error (skipping): {e}")

        return boxes_list, scores_list, labels_list, weights_list

    @staticmethod
    def _flip_boxes_h(boxes: list) -> list:
        return [[1 - x2, y1, 1 - x1, y2] for x1, y1, x2, y2 in boxes]

    @staticmethod
    def _flip_boxes_v(boxes: list) -> list:
        return [[x1, 1 - y2, x2, 1 - y1] for x1, y1, x2, y2 in boxes]

    # ── main inference ────────────────────────────────────────────────────────

    def __call__(self, image: Union[PIL.Image.Image, np.ndarray],
                 final_conf: float = 0.25, verbose: bool = False) -> list:
        if isinstance(image, PIL.Image.Image):
            IMG_WIDTH, IMG_HEIGHT = image.size
            img_np = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        else:
            IMG_HEIGHT, IMG_WIDTH = image.shape[:2]
            img_np = image

        if self.preprocessor is not None:
            img_np = self.preprocessor(img_np)

        # normal forward pass
        bl, sl, ll, wl = self._collect(img_np, verbose, weight_scale=1.0)

        # TTA: horizontal + vertical flip (lower weight — auxiliary views)
        if self.use_tta:
            img_h = cv2.flip(img_np, 1)
            for boxes, scores, labels, weight in zip(*self._collect(img_h, verbose, 0.6)):
                bl.append(self._flip_boxes_h(boxes) if boxes else [])
                sl.append(scores); ll.append(labels); wl.append(weight)

            img_v = cv2.flip(img_np, 0)
            for boxes, scores, labels, weight in zip(*self._collect(img_v, verbose, 0.6)):
                bl.append(self._flip_boxes_v(boxes) if boxes else [])
                sl.append(scores); ll.append(labels); wl.append(weight)

        if all(len(s) == 0 for s in sl):
            return []

        boxes, scores, labels = weighted_boxes_fusion(
            bl, sl, ll,
            weights=wl,
            iou_thr=self.iou_thr,
            skip_box_thr=self.skip_box_thr,
            conf_type="avg",
        )

        if scores.ndim == 0 or len(scores) == 0:
            return []

        predictions = []
        for box, score, label in zip(boxes, scores, labels):
            cls_id    = int(label)
            threshold = self.cls_conf_overrides.get(cls_id, final_conf)
            if float(score) < threshold:
                continue
            x1 = float(box[0]) * IMG_WIDTH
            y1 = float(box[1]) * IMG_HEIGHT
            x2 = float(box[2]) * IMG_WIDTH
            y2 = float(box[3]) * IMG_HEIGHT
            predictions.append({
                "bbox":        [x1, y1, x2 - x1, y2 - y1],
                "category_id": cls_id,
                "score":       float(score),  # COCO ranks by score; must be preserved
            })
        # Confidence-desc so the harness/COCO consumer reads ranked output.
        predictions.sort(key=lambda d: -d["score"])
        return predictions
