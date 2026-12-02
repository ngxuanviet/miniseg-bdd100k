"""RF-DETR segmentation predictor with torch / ONNX Runtime / OpenVINO backends.

All backends share numpy pre/post-processing mirroring rfdetr:
  pre : BGR->RGB, bilinear resize (half-pixel, no antialias) to (R,R) [squash, no letterbox], /255, ImageNet mean/std
  net : (dets cxcywh-norm [1,Q,4], logits [1,Q,C], masks [1,Q,Hm,Wm]) -- rfdetr export-mode forward / ONNX
  post: sigmoid, top-num_select over flattened (Q*C), threshold, scale boxes to original size,
        mask logits bilinear-upsampled to original size, >0.
"""
from __future__ import annotations
import time
import cv2
import numpy as np
from .base import Predictor, masks_to_rle, COCO91_TO_BDD, FT_MAP

MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
CLASSES = {"nano": "RFDETRSegNano", "small": "RFDETRSegSmall", "medium": "RFDETRSegMedium",
           "large": "RFDETRSegLarge"}


class RFDetrPredictor(Predictor):
    def __init__(self, path, runtime="torch", variant="nano", resolution=None, conf=0.001, num_select=100,
                 class_map="coco", threads=4, torch_ckpt=None, label_offset=0):
        super().__init__()
        self.runtime, self.conf, self.nsel, self.threads = runtime, conf, num_select, threads
        self.cmap = COCO91_TO_BDD if class_map == "coco" else FT_MAP
        self.nms_mode = "e2e"; self._tm = 0.0
        self.label_offset = label_offset
        self.name = f"rfdetr:{runtime}:{path}"
        if runtime == "torch":
            import torch, rfdetr
            torch.set_num_threads(threads)
            m = getattr(rfdetr, CLASSES[variant])(pretrain_weights=str(path))
            self._net = m.model.model.eval(); self._net.export()
            self._torch = torch
            self.res = resolution or m.model.resolution
            self.input_hw = (self.res, self.res)
            self._run = self._run_torch
        elif runtime == "ort":
            import onnxruntime as ort
            so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
            self.threads_applied = threads
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
            self._in = self._s.get_inputs()[0].name
            self.res = resolution or self._s.get_inputs()[0].shape[2]
            self.input_hw = (self.res, self.res)
            self._run = self._run_ort
        elif runtime == "openvino":
            import openvino as ov
            core = ov.Core()
            cfg = {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": threads}
            self._c = core.compile_model(core.read_model(str(path)), "CPU", cfg)
            self.res = resolution or self._c.input(0).shape[2]
            self.input_hw = (self.res, self.res)
            self._req = self._c.create_infer_request()
            self._run = self._run_ov
        else:
            raise ValueError(runtime)

    # --- raw forward -------------------------------------------------------------
    def _run_torch(self, x):
        with self._torch.inference_mode():
            return [o.numpy() for o in self._net(self._torch.from_numpy(x))]

    def _run_ort(self, x):
        return self._s.run(None, {self._in: x})

    def _run_ov(self, x):
        r = self._req.infer({0: x})
        return [r[o] for o in self._c.outputs]

    # --- pipeline ---------------------------------------------------------------
    def preprocess(self, img_bgr):
        # float32 resize (torchvision resizes the float tensor, so no uint8 rounding before interpolation)
        r = cv2.resize(img_bgr.astype(np.float32), (self.res, self.res), interpolation=cv2.INTER_LINEAR)
        x = r[:, :, ::-1].transpose(2, 0, 1) * np.float32(1 / 255.0)
        return np.ascontiguousarray(((x - MEAN) / STD)[None])

    def forward(self, x):
        return self._run(x)

    def postprocess(self, outs, h, w):
        by_name = {}
        for o in outs:
            a = np.asarray(o)
            if a.ndim == 4: by_name["masks"] = a[0]
            elif a.shape[-1] == 4 and a.ndim == 3: by_name["dets"] = a[0]
            else: by_name["logits"] = a[0]
        logits, boxes, masks = by_name["logits"], by_name["dets"], by_name["masks"]
        sc = 1.0 / (1.0 + np.exp(-np.clip(logits, -88, 88).astype(np.float32)))
        flat = sc.reshape(-1)
        k = min(self.nsel, flat.size)
        top = np.argpartition(-flat, k - 1)[:k]
        top = top[np.argsort(-flat[top], kind="stable")]
        top = top[flat[top] > self.conf]
        C = sc.shape[1]
        q, c = top // C, top % C
        c = c + self.label_offset
        keep = np.array([i for i, cc in enumerate(c) if int(cc) in self.cmap], dtype=int)
        if len(keep) == 0:
            return []
        q, c, s = q[keep], c[keep], flat[top][keep]
        cx, cy, bw, bh = boxes[q].T
        x1 = np.clip((cx - bw / 2) * w, 0, w); y1 = np.clip((cy - bh / 2) * h, 0, h)
        x2 = np.clip((cx + bw / 2) * w, 0, w); y2 = np.clip((cy + bh / 2) * h, 0, h)
        ml = masks[q]
        tm = time.perf_counter()
        up = np.empty((len(q), h, w), np.uint8)
        for i in range(len(q)):
            up[i] = cv2.resize(ml[i], (w, h), interpolation=cv2.INTER_LINEAR) > 0
        self._tm = (time.perf_counter() - tm) * 1e3
        return q, c, s, (x1, y1, x2, y2), up

    def predict(self, img_bgr):
        h, w = img_bgr.shape[:2]
        t0 = time.perf_counter(); x = self.preprocess(img_bgr)
        t1 = time.perf_counter(); outs = self.forward(x)
        t2 = time.perf_counter(); res = self.postprocess(outs, h, w)
        t3 = time.perf_counter()
        self.timings.update(pre=(t1 - t0) * 1e3, infer=(t2 - t1) * 1e3, post=(t3 - t2) * 1e3 - self._tm, mask=self._tm, rle=0.0)
        if not res:
            return []
        q, c, s, (x1, y1, x2, y2), up = res
        rles = masks_to_rle(up)
        self.timings["rle"] = (time.perf_counter() - t3) * 1e3
        return [dict(category_id=self.cmap[int(c[i])], score=float(s[i]),
                     bbox=[float(x1[i]), float(y1[i]), float(x2[i] - x1[i]), float(y2[i] - y1[i])],
                     segmentation_rle=rles[i]) for i in range(len(q))]
