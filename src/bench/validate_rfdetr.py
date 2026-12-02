"""Validate our torch/ORT/OpenVINO RF-DETR runners against rfdetr's own predict() on N val images.
python -m src.bench.validate_rfdetr --pt runs/weights/rf-detr-seg-nano.pt --onnx <onnx> --variant nano --n 10"""
import argparse, glob, json, os
import cv2, numpy as np
from ..infer.base import COCO91_TO_BDD


def iou_box(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", required=True); ap.add_argument("--onnx", required=True)
    ap.add_argument("--variant", default="nano"); ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--thr", type=float, default=0.3); ap.add_argument("--out", default="results/rfdetr_validation.json")
    a = ap.parse_args()
    import rfdetr
    from pycocotools import mask as mu
    from ..infer.rfdetr import RFDetrPredictor, CLASSES
    ref = getattr(rfdetr, CLASSES[a.variant])(pretrain_weights=a.pt)
    files = sorted(glob.glob("data/pilot_s/images/val/*.jpg"))[:a.n]
    preds = {"torch": RFDetrPredictor(a.pt, "torch", a.variant, conf=a.thr),
             "ort": RFDetrPredictor(a.onnx, "ort", conf=a.thr),
             "openvino": RFDetrPredictor(a.onnx, "openvino", conf=a.thr)}
    res = {k: dict(n_ref=0, n_ours=0, matched=0, box_iou=[], mask_iou=[], score_diff=[]) for k in preds}
    for f in files:
        img = cv2.imread(f)
        d = ref.predict(img[:, :, ::-1].copy(), threshold=a.thr)
        refd = [(int(c), float(s), b, m) for c, s, b, m in zip(d.class_id, d.confidence, d.xyxy, d.mask)
                if int(c) in COCO91_TO_BDD]
        for k, P in preds.items():
            ours = P.predict(img); R = res[k]; R["n_ref"] += len(refd); R["n_ours"] += len(ours)
            used = set()
            for c, s, b, m in refd:
                best, bi = 0, None
                for j, o in enumerate(ours):
                    if j in used or o["category_id"] != COCO91_TO_BDD[c]: continue
                    ob = [o["bbox"][0], o["bbox"][1], o["bbox"][0] + o["bbox"][2], o["bbox"][1] + o["bbox"][3]]
                    v = iou_box(b, ob)
                    if v > best: best, bi = v, j
                if bi is not None and best > 0.5:
                    used.add(bi); o = ours[bi]; R["matched"] += 1; R["box_iou"].append(best)
                    om = mu.decode({"size": o["segmentation_rle"]["size"], "counts": o["segmentation_rle"]["counts"].encode()})
                    mi = (om.astype(bool) & m).sum() / max(1, (om.astype(bool) | m).sum())
                    R["mask_iou"].append(float(mi)); R["score_diff"].append(abs(o["score"] - s))
    out = {}
    for k, R in res.items():
        out[k] = dict(n_ref=R["n_ref"], n_ours=R["n_ours"], matched=R["matched"],
                      box_iou_mean=float(np.mean(R["box_iou"])), box_iou_min=float(np.min(R["box_iou"])),
                      mask_iou_mean=float(np.mean(R["mask_iou"])), mask_iou_min=float(np.min(R["mask_iou"])),
                      score_absdiff_mean=float(np.mean(R["score_diff"])), score_absdiff_max=float(np.max(R["score_diff"])))
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
