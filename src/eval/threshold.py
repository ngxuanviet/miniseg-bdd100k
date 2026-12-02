"""Deploy confidence threshold: max F1 at mask IoU 0.5 (greedy, same-class matching) on a split (tune)."""
from __future__ import annotations
import json
from collections import defaultdict
import numpy as np
from pycocotools import mask as mu


def select_conf(pred, gt_json, iou_thr=0.5, grid=None):
    """pred: list of COCO results or json path. Returns (best_conf, best_f1, curve{conf:f1}).
    Greedy matching by descending score is computed once; TPs at threshold t are those matched dets with score>=t."""
    if not isinstance(pred, list):
        pred = json.load(open(pred))
    gt = json.load(open(gt_json))
    gts = defaultdict(list)
    for a in gt["annotations"]:
        gts[(a["image_id"], a["category_id"])].append(a)
    n_gt = len(gt["annotations"])
    dts = defaultdict(list)
    for d in pred:
        dts[(d["image_id"], d["category_id"])].append(d)
    scores, tp = [], []
    for key, ds in dts.items():
        ds = sorted(ds, key=lambda d: -d["score"])
        g = gts.get(key, [])
        if g:
            iou = mu.iou([d["segmentation"] for d in ds], [a["segmentation"] for a in g], [0] * len(g))
            used = set()
        for i, d in enumerate(ds):
            hit = 0
            if g:
                j = [(iou[i, k], k) for k in range(len(g)) if k not in used and iou[i, k] >= iou_thr]
                if j:
                    used.add(max(j)[1]); hit = 1
            scores.append(d["score"]); tp.append(hit)
    scores = np.array(scores); tp = np.array(tp)
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2) if grid is None else grid
    curve = {}
    for t in grid:
        m = scores >= t
        curve[float(t)] = float(2 * tp[m].sum() / max(1, m.sum() + n_gt))
    best = max(curve, key=lambda t: (curve[t], -t))
    return best, curve[best], curve
