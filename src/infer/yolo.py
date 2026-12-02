"""Ultralytics YOLO seg predictor (.pt/.onnx/_openvino_model/.tflite/.engine via AutoBackend)."""
from __future__ import annotations
import time
from pathlib import Path
import numpy as np
from .base import Predictor, masks_to_rle, COCO80_TO_BDD, FT_MAP, rect_hw


class YoloPredictor(Predictor):
    def __init__(self, path, imgsz=640, conf=0.001, max_det=100, class_map="ft", threads=4,
                 iou=0.7, quantize=None, nms_mode="auto"):
        super().__init__()
        from ultralytics import YOLO
        import torch
        torch.set_num_threads(threads)
        if str(path).endswith(".pt") or Path(path).is_dir() or str(path).endswith(".onnx"):
            from .threads import pin_threads
            pin_threads(threads)
        self.name = f"yolo:{path}"
        self.model = YOLO(str(path), task="segment")
        self.imgsz, self.conf, self.max_det, self.iou, self.quantize = imgsz, conf, max_det, iou, quantize
        self.cmap = FT_MAP if class_map in ("ft", "bdd") else COCO80_TO_BDD
        self.threads = threads
        self.is_pt = str(path).endswith(".pt")
        if self.is_pt:
            head = self.model.model.model[-1]
            can_e2e = getattr(head, "one2one_cv2", None) is not None
            self.nms_mode = ("e2e" if can_e2e else "nms") if nms_mode == "auto" else nms_mode
            if self.nms_mode == "e2e" and not can_e2e:
                raise ValueError("model has no one2one head; cannot run e2e")
            self.input_hw = rect_hw(imgsz)
        else:  # exports: end2end is stored in metadata; input shape read from the artifact
            self.nms_mode = nms_mode if nms_mode != "auto" else "?"
            self.input_hw = None

    _probed = False

    def _probe(self):
        """Read actual end2end mode and static input shape from the loaded backend."""
        self._probed = True
        try:
            be = self.model.predictor.model
            self.nms_mode = "e2e" if getattr(be, "end2end", False) else "nms"
            if not self.is_pt:
                b = getattr(be, "backend", be)
                if hasattr(b, "session"):
                    shp = b.session.get_inputs()[0].shape
                elif hasattr(b, "ov_compiled_model"):
                    shp = list(b.ov_compiled_model.input(0).shape)
                else:
                    shp = None
                if shp and all(isinstance(v, int) for v in shp):
                    self.input_hw = (int(shp[2]), int(shp[3]))
        except Exception:
            pass

    def predict(self, img_bgr):
        kw = {"nms": False} if (self.is_pt and self.nms_mode == "e2e") else {}
        r = self.model.predict(img_bgr, imgsz=self.imgsz, conf=self.conf, iou=self.iou, max_det=self.max_det,
                               retina_masks=True, verbose=False, device="cpu", **kw)[0]
        sp = r.speed
        if not self._probed:
            self._probe()
        self.timings.update(pre=sp["preprocess"], infer=sp["inference"], post=sp["postprocess"], mask=0.0, rle=0.0)
        out = []
        if r.boxes is None or len(r.boxes) == 0:
            return out
        cls = r.boxes.cls.cpu().numpy().astype(int); sc = r.boxes.conf.cpu().numpy()
        keep = [i for i, c in enumerate(cls) if c in self.cmap]
        if not keep:
            return out
        t = time.perf_counter()
        xyxy = r.boxes.xyxy.cpu().numpy()[keep]
        m = r.masks.data if r.masks is not None else None  # lazy: materialised here, timed as 'mask'
        self.timings["mask"] = (time.perf_counter() - t) * 1e3
        t = time.perf_counter()
        m = m[keep] if m is not None else None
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
