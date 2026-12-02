"""Ultralytics YOLO seg predictor (.pt/.onnx/_openvino_model/.tflite/.engine via AutoBackend)."""
from __future__ import annotations
import time
import numpy as np
from .base import Predictor, masks_to_rle, COCO80_TO_BDD, FT_MAP


class YoloPredictor(Predictor):
    def __init__(self, path, imgsz=640, conf=0.001, max_det=100, class_map="ft", threads=4,
                 iou=0.7, quantize=None):
        super().__init__()
        from ultralytics import YOLO
        import torch
        torch.set_num_threads(threads)
        self.name = f"yolo:{path}"
        self.model = YOLO(str(path), task="segment")
        self.imgsz, self.conf, self.max_det, self.iou, self.quantize = imgsz, conf, max_det, iou, quantize
        self.cmap = FT_MAP if class_map == "ft" else COCO80_TO_BDD
        self.threads = threads

    def predict(self, img_bgr):
        r = self.model.predict(img_bgr, imgsz=self.imgsz, conf=self.conf, iou=self.iou, max_det=self.max_det,
                               retina_masks=True, verbose=False, device="cpu")[0]
        sp = r.speed
        self.timings.update(pre=sp["preprocess"], infer=sp["inference"], post=sp["postprocess"], rle=0.0)
        out = []
        if r.boxes is None or len(r.boxes) == 0:
            return out
        cls = r.boxes.cls.cpu().numpy().astype(int); sc = r.boxes.conf.cpu().numpy()
        keep = [i for i, c in enumerate(cls) if c in self.cmap]
        if not keep:
            return out
        t = time.perf_counter()
        xyxy = r.boxes.xyxy.cpu().numpy()[keep]
        m = r.masks.data[keep] if r.masks is not None else None
        # retina_masks=True -> masks already at original (H,W)
        assert m is not None and m.shape[1:] == img_bgr.shape[:2], (None if m is None else m.shape, img_bgr.shape)
        rles = masks_to_rle(m)
        self.timings["rle"] = (time.perf_counter() - t) * 1e3
        for j, i in enumerate(keep):
            x1, y1, x2, y2 = xyxy[j]
            out.append(dict(category_id=self.cmap[cls[i]], score=float(sc[i]),
                            bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                            segmentation_rle=rles[j]))
        return out
