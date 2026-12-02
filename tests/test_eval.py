import json, numpy as np
from src.eval import evaluate
from src.eval.coco_eval import _run, _fast_ap, _load_preds
from pycocotools.coco import COCO

GT = "data/pilot_s/coco/val.json"

def gt_as_preds():
    d = json.load(open(GT))
    return [{"image_id": a["image_id"], "category_id": a["category_id"], "score": 1.0,
             "bbox": a["bbox"], "segmentation": a["segmentation"]} for a in d["annotations"]]

def test_gt_as_pred_is_perfect():
    r = evaluate(gt_as_preds(), GT)
    assert r["mask_map"] > 0.99 and r["box_map"] > 0.99, r
    assert r["ap_small"] > 0.99 and r["ap_large"] > 0.99

def test_bootstrap_matches_cocoeval():
    # fast AP over all images must equal COCOeval per-class AP for a noisy prediction set
    rng = np.random.default_rng(0)
    p = gt_as_preds()
    for d in p:
        d["score"] = float(rng.random())
        if rng.random() < 0.3: d["category_id"] = int(rng.integers(1, 9))
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(GT)
    E = _run(gt, _load_preds(p), "segm")
    from src.eval.coco_eval import _per_class_ap
    pc = _per_class_ap(E)
    idx = list(range(len(E.params.imgIds)))
    for k, c in enumerate(E.params.catIds):
        a, b = _fast_ap(E, idx, k), pc[c]
        assert (np.isnan(a) and np.isnan(b)) or abs(a - b) < 1e-9, (c, a, b)

def test_empty_preds():
    r = evaluate([], GT)
    assert r["mask_map"] <= 0 or np.isnan(r["mask_map"]) or r["mask_map"] == 0

def test_cluster_bootstrap_and_threshold():
    from src.eval import select_conf
    p = gt_as_preds()
    r = evaluate(p, GT, ci=True, ci_n=20)
    assert "cluster" in r["ci95"]["unit"] and r["ci95"]["mask_map"][0] > 0.99
    assert r["ci95_image"]["unit"] == "image"
    best, f1, _ = select_conf(p, GT)
    assert f1 > 0.99
