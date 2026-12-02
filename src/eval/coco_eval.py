"""Single evaluation module for Pilot-S (spec section 4).

evaluate(pred_json, gt_json, ci=False) -> dict with mask/box metrics.
Predictions: COCO results list (category_id, score, bbox xywh, segmentation RLE at original res).
CLI: python -m src.eval.coco_eval --pred p.json --gt data/pilot_s/coco/val.json [--ci] [--out m.json]
"""
from __future__ import annotations
import argparse, contextlib, io, json
from collections import defaultdict
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

CLASS_NAMES = {1: "pedestrian", 2: "rider", 3: "car", 4: "truck", 5: "bus",
               6: "train", 7: "motorcycle", 8: "bicycle"}
TWO_WHEEL = (2, 7, 8)  # rider, motorcycle, bicycle
CONF_MIN, MAX_DET = 0.001, 100


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def _load_preds(pred, max_det=MAX_DET, conf_min=CONF_MIN):
    if isinstance(pred, (str, bytes)) or hasattr(pred, "__fspath__"):
        pred = json.load(open(pred))
    by_img = defaultdict(list)
    for p in pred:
        if p["score"] >= conf_min:
            by_img[p["image_id"]].append(p)
    out = []
    for lst in by_img.values():
        lst.sort(key=lambda d: -d["score"])
        out.extend(lst[:max_det])
    return out


def _nanmean(xs):
    xs = [x for x in xs if x is not None and not np.isnan(x)]
    return float(np.mean(xs)) if xs else float("nan")


def _run(gt: COCO, preds, iou_type):
    with _quiet():
        dt = gt.loadRes(preds) if preds else COCO()
        if not preds:
            dt.dataset = {"images": gt.dataset["images"], "categories": gt.dataset["categories"], "annotations": []}
            dt.createIndex()
        E = COCOeval(gt, dt, iou_type)
        E.params.maxDets = [1, 10, MAX_DET]
        E.evaluate(); E.accumulate(); E.summarize()
    return E


def _per_class_ap(E):
    """AP (IoU .5:.95, area all, maxDet 100) per category id; NaN if no GT."""
    prec = E.eval["precision"]  # T,R,K,A,M
    res = {}
    for k, cid in enumerate(E.params.catIds):
        p = prec[:, :, k, 0, 2]
        p = p[p > -1]
        res[cid] = float(p.mean()) if p.size else float("nan")
    return res


def _two_wheel(per_class):
    vals = {c: per_class.get(c, float("nan")) for c in TWO_WHEEL}
    ok = {c: v for c, v in vals.items() if not np.isnan(v)}
    skipped = [CLASS_NAMES[c] for c in TWO_WHEEL if c not in ok]
    return (float(np.mean(list(ok.values()))) if ok else float("nan")), skipped


def _fast_ap(E, img_idx, k):
    """AP for class index k, using precomputed evalImgs (area 'all') over image index list (with repeats)."""
    p = E.params
    I = len(p.imgIds); A = len(p.areaRng)
    maxDet = p.maxDets[-1]
    es = [E.evalImgs[k * A * I + i] for i in img_idx]
    es = [e for e in es if e is not None]
    if not es:
        return float("nan")
    scores = np.concatenate([e["dtScores"][:maxDet] for e in es])
    order = np.argsort(-scores, kind="mergesort")
    dtm = np.concatenate([e["dtMatches"][:, :maxDet] for e in es], axis=1)[:, order]
    dtig = np.concatenate([e["dtIgnore"][:, :maxDet] for e in es], axis=1)[:, order]
    gtig = np.concatenate([e["gtIgnore"] for e in es])
    npig = np.count_nonzero(gtig == 0)
    if npig == 0:
        return float("nan")
    tps = np.logical_and(dtm, ~dtig); fps = np.logical_and(~dtm.astype(bool), ~dtig)
    tp_sum = np.cumsum(tps, axis=1).astype(float); fp_sum = np.cumsum(fps, axis=1).astype(float)
    recThrs = p.recThrs; aps = []
    for tp, fp in zip(tp_sum, fp_sum):
        nd = len(tp)
        rc = tp / npig
        pr = (tp / (fp + tp + np.spacing(1))).tolist()
        q = np.zeros(len(recThrs))
        for i in range(nd - 1, 0, -1):
            if pr[i] > pr[i - 1]:
                pr[i - 1] = pr[i]
        inds = np.searchsorted(rc, recThrs, side="left")
        try:
            for ri, pi in enumerate(inds):
                q[ri] = pr[pi]
        except IndexError:
            pass
        aps.append(q.mean())
    return float(np.mean(aps))


def cluster_of(file_name: str) -> str:
    """BDD frames are '<video>-<frame>.jpg'; cluster = video prefix."""
    return file_name.split("-")[0]


def bootstrap(E, n=200, seed=0, clusters=None):
    """Bootstrap on a COCOeval (segm) that has run evaluate(); returns CI dict.
    clusters=None: resample images. clusters=list (per image, aligned with E.params.imgIds): resample clusters
    (video sequences) with replacement and take all their images."""
    rng = np.random.default_rng(seed)
    I = len(E.params.imgIds); cats = E.params.catIds
    if clusters is not None:
        uniq = sorted(set(clusters)); members = {c: [i for i, x in enumerate(clusters) if x == c] for c in uniq}
    names = {c: CLASS_NAMES.get(c, str(c)) for c in cats}
    samples = {c: [] for c in cats}; tw = []; mm = []
    for _ in range(n):
        if clusters is None:
            idx = rng.integers(0, I, I)
        else:
            pick = rng.integers(0, len(uniq), len(uniq))
            idx = np.array([j for k in pick for j in members[uniq[k]]], dtype=int)
        ap = {c: _fast_ap(E, idx, k) for k, c in enumerate(cats)}
        for c in cats:
            samples[c].append(ap[c])
        tw.append(_two_wheel(ap)[0]); mm.append(_nanmean(list(ap.values())))
    def ci(x):
        x = np.array(x, float)
        if np.all(np.isnan(x)):
            return [float("nan")] * 2
        return [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]
    return {"per_class": {names[c]: ci(samples[c]) for c in cats},
            "ap_two_wheel": ci(tw), "mask_map": ci(mm), "n_resamples": n,
            "unit": "image" if clusters is None else f"cluster(video prefix, {len(uniq)} clusters)"}


def evaluate(pred_json, gt_json, ci: bool = False, ci_n: int = 200) -> dict:
    with _quiet():
        gt = COCO(str(gt_json))
    preds = _load_preds(pred_json)
    out = {"n_images": len(gt.getImgIds()), "n_preds": len(preds)}
    Es = {}
    for it in ("segm", "bbox"):
        P = preds
        if it == "bbox":  # bbox eval ignores segmentation, drop for speed
            P = [{k: v for k, v in d.items() if k != "segmentation"} for d in preds]
        E = _run(gt, P, it); Es[it] = E
        s = E.stats
        key = "mask" if it == "segm" else "box"
        out[f"{key}_map"] = float(s[0]); out[f"{key}_map50"] = float(s[1]); out[f"{key}_map75"] = float(s[2])
        if it == "segm":
            out["ap_small"], out["ap_medium"], out["ap_large"] = (float(s[3]), float(s[4]), float(s[5]))
        pc = _per_class_ap(E)
        out[f"{key}_ap_per_class"] = {CLASS_NAMES.get(c, str(c)): pc[c] for c in pc}
        if it == "segm":
            tw, skipped = _two_wheel(pc)
            out["ap_two_wheel"] = tw; out["ap_two_wheel_skipped"] = skipped
    out["ap_per_class"] = out["mask_ap_per_class"]
    if ci:  # primary CI = cluster (video) bootstrap; image-level kept for reference
        E = Es["segm"]
        cl = [cluster_of(gt.imgs[i]["file_name"]) for i in E.params.imgIds]
        out["ci95"] = bootstrap(E, ci_n, clusters=cl)
        out["ci95_image"] = bootstrap(E, ci_n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True); ap.add_argument("--gt", default="data/pilot_s/coco/val.json")
    ap.add_argument("--ci", action="store_true"); ap.add_argument("--out")
    a = ap.parse_args()
    r = evaluate(a.pred, a.gt, ci=a.ci)
    s = json.dumps(r, indent=1, default=float)
    print(s)
    if a.out:
        open(a.out, "w").write(s)


if __name__ == "__main__":
    main()
