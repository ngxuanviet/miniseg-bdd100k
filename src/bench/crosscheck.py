"""Eval cross-check (spec s4): our evaluate() on torch predictions vs ultralytics model.val().
python -m src.bench.crosscheck --weights runs/train/y26n_640/weights/best.pt --pred <pred.json> --imgsz 640"""
import argparse, json
from ..eval import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--pred", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--data", default="data/pilot_s/yolo/data_valreport.yaml")
    ap.add_argument("--out", default="results/crosscheck_eval.json")
    a = ap.parse_args()
    ours = evaluate(a.pred, "data/pilot_s/coco/val.json")
    from ultralytics import YOLO
    import os, yaml, tempfile  # yaml has `path: .` which ultralytics resolves against cwd/datasets_dir -> use abs path
    cfg = yaml.safe_load(open(a.data)); cfg["path"] = os.path.abspath(os.path.dirname(a.data))
    a.data = os.path.join(tempfile.mkdtemp(), "data_abs.yaml"); yaml.safe_dump(cfg, open(a.data, "w"))
    r = YOLO(a.weights).val(data=a.data, imgsz=a.imgsz, conf=0.001, max_det=100, batch=1, device="cpu", plots=False,
                            verbose=False)
    ul = dict(mask_map=float(r.seg.map), mask_map50=float(r.seg.map50), box_map=float(r.box.map), box_map50=float(r.box.map50))
    o = dict(mask_map=ours["mask_map"], mask_map50=ours["mask_map50"], box_map=ours["box_map"], box_map50=ours["box_map50"])
    diff = {k: (o[k] - ul[k]) * 100 for k in o}  # in mAP points (x100)
    res = dict(ours=o, ultralytics=ul, diff_points=diff)
    json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
