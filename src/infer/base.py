"""Common predictor interface for Pilot-S."""
from __future__ import annotations
import numpy as np
from pycocotools import mask as mask_util

# BDD category ids (COCO json): 1 pedestrian 2 rider 3 car 4 truck 5 bus 6 train 7 motorcycle 8 bicycle
# Ultralytics COCO-80 index -> BDD id (zero-shot; no rider)
COCO80_TO_BDD = {0: 1, 1: 8, 2: 3, 3: 7, 5: 5, 6: 6, 7: 4}
# COCO-91 category id (RF-DETR pretrained) -> BDD id
COCO91_TO_BDD = {1: 1, 2: 8, 3: 3, 4: 7, 6: 5, 7: 6, 8: 4}
FT_MAP = {i: i + 1 for i in range(8)}  # fine-tuned (BDD) 0..7 -> 1..8
BDD_MAP = FT_MAP
CLASS_MAPS = {'bdd': 'ft', 'coco': 'coco'}


def rect_hw(imgsz: int, h0=720, w0=1280, stride=32):
    """Minimal stride-multiple rectangle ultralytics letterboxes to for a 1280x720 frame (640->(384,640))."""
    import math
    r = imgsz / max(h0, w0)
    return int(math.ceil(h0 * r / stride) * stride), int(math.ceil(w0 * r / stride) * stride)

TIMING_KEYS = ("decode", "pre", "infer", "post", "mask", "rle")  # mask = lazy mask materialisation / upsample


def masks_to_rle(masks) -> list[dict]:
    """masks: (N,H,W) bool/uint8 torch tensor or ndarray -> list of COCO RLE dicts (str counts).
    Column-major layout is produced by one contiguous (N,W,H) transpose, then each mask is a
    Fortran-ordered (H,W) view (no per-mask copy)."""
    if len(masks) == 0:
        return []
    if hasattr(masks, "permute"):  # torch
        u = masks.to(__import__("torch").uint8).transpose(1, 2).contiguous().numpy()
    else:
        u = np.ascontiguousarray(np.asarray(masks, dtype=np.uint8).transpose(0, 2, 1))
    rles = [mask_util.encode(u[i].T) for i in range(len(u))]
    for r in rles:
        r["counts"] = r["counts"].decode("ascii")
    return rles


class Predictor:
    """predict(img_bgr) -> list[dict(category_id, score, bbox[xywh], segmentation_rle)].
    After each call, self.timings holds ms for pre/infer/post/rle (decode is added by caller via
    predict_path). Subclasses implement _predict."""
    name = "base"

    def __init__(self):
        self.timings = {k: 0.0 for k in TIMING_KEYS}

    def predict(self, img_bgr: np.ndarray) -> list[dict]:
        raise NotImplementedError

    def predict_path(self, path: str) -> list[dict]:
        import cv2, time
        t = time.perf_counter()
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        d = (time.perf_counter() - t) * 1e3
        out = self.predict(img)
        self.timings["decode"] = d
        return out

    def warmup_input(self, img_bgr):
        """Preprocessed-tensor forward-only benchmarking hook (optional)."""
        return None
