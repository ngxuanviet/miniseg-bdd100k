"""Benchmark CLI (spec section 5). Parent prepares the artifact, launches an isolated worker subprocess (env set for
ISA mode), then evaluates predictions and appends a row to results/matrix.csv.

python -m src.bench.bench --model runs/weights/yolo26n-seg.pt --family yolo --imgsz 640 --runtime ort \
   --precision fp32 --isa default --split val --tag yolo26n-seg --class-map coco --notes "zero-shot COCO pretrained"

--tag and --class-map (bdd|coco) are mandatory (never inferred from paths). `.pt` + non-torch runtime is exported
with the same rectangular input as torch (640 -> 384x640, 960 -> 544x960); cache key = weights sha1.
"""
from __future__ import annotations
import argparse, csv, json, os, resource, subprocess, sys, threading, time
from pathlib import Path
import numpy as np

COLS = ("model,family,train_imgsz,eval_imgsz,runtime,precision,hw_profile,isa,mask_map,mask_map50,box_map,ap_small,"
        "ap_medium,ap_large,ap_two_wheel,ap_per_class_json,lat_infer_p50,lat_infer_p95,lat_e2e_p50,lat_e2e_p95,"
        "thr_img_s,repeat_spread_pct,peak_rss_mb,model_size_mb,input_shape,nms,threads,deploy_conf,"
        "thr_deploy_img_s,notes").split(",")
MATRIX = Path("results/matrix.csv")


def size_mb(p):
    p = Path(p)
    if p.is_dir():
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6
    return p.stat().st_size / 1e6


def pct(x, q): return float(np.percentile(x, q))


def load_split(split):
    gt = json.load(open(f"data/pilot_s/coco/{split}.json"))
    root = Path(f"data/pilot_s/images/{split}")
    return gt["images"], [str(root / i["file_name"]) for i in gt["images"]]


def full_pass(P, imgs, paths):
    preds = []; t0 = time.perf_counter()
    for im, p in zip(imgs, paths):
        for d in P.predict_path(p):
            preds.append(dict(image_id=im["id"], category_id=d["category_id"], score=d["score"], bbox=d["bbox"],
                              segmentation=d["segmentation_rle"]))
    return preds, time.perf_counter() - t0


# ----------------------------------------------------------------------------- worker
def worker(a):
    import psutil
    from ..infer import build_predictor
    proc = psutil.Process(); peak = [0]; stop = threading.Event()

    def sampler():
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss); time.sleep(0.05)
    threading.Thread(target=sampler, daemon=True).start()

    imgs, paths = load_split(a.split)
    P = build_predictor(a.family, a.artifact, a.runtime, a.imgsz, a.class_map, threads=a.threads,
                        variant=a.variant, conf=a.conf, nms_mode=a.nms)
    for p in paths[-20:]: P.predict_path(p)  # warm-up (20)
    bench_paths = paths[:a.n_timed]
    rep = []; sums = {k: [] for k in ("decode", "pre", "infer", "post", "mask", "rle")}; ndet = []
    for r in range(a.repeats):
        e2e, inf = [], []
        for p in bench_paths:
            t = time.perf_counter(); out = P.predict_path(p); e2e.append((time.perf_counter() - t) * 1e3)
            inf.append(P.timings["infer"]); ndet.append(len(out))
            for k in sums: sums[k].append(P.timings[k])
        rep.append(dict(e2e_p50=pct(e2e, 50), e2e_p95=pct(e2e, 95), inf_p50=pct(inf, 50), inf_p95=pct(inf, 95)))
    preds, wall = full_pass(P, imgs, paths)  # eval-conf pass: throughput + predictions
    res = dict(rep=rep, thr=len(imgs) / wall, wall=wall, n=len(imgs),
               mean_ms={k: float(np.mean(v)) for k, v in sums.items()}, mean_dets=float(np.mean(ndet)),
               isa_env=os.environ.get("ONEDNN_MAX_CPU_ISA"), n_preds=len(preds),
               input_hw=list(P.input_hw) if getattr(P, "input_hw", None) else None, nms_mode=P.nms_mode)
    stop.set()
    res["rss"] = max(peak[0], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024) / 1e6
    from .. import infer as _i
    from ..infer.threads import APPLIED
    res["threads_applied"] = dict(APPLIED, requested=a.threads)
    Path(a.pred_out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(preds, open(a.pred_out, "w"))
    # deploy threshold: max F1 @ mask IoU 0.5 on tune, then throughput at that conf (2 passes)
    from ..eval import select_conf
    timgs, tpaths = load_split("tune")
    tpreds, _ = full_pass(P, timgs, tpaths)
    best, f1, _ = select_conf(tpreds, "data/pilot_s/coco/tune.json")
    P.conf = best; thr = []
    for _ in range(2):
        pr, w = full_pass(P, imgs, paths); thr.append(len(imgs) / w)
    res.update(deploy_conf=best, deploy_f1_tune=f1, thr_deploy=thr, deploy_dets_per_img=len(pr) / len(imgs))
    json.dump(res, open(a.worker_out, "w"))


# ----------------------------------------------------------------------------- parent
def resolve_nms(a):
    """YOLO26 (has one2one head) -> e2e (NMS-free, default deployment mode); YOLO11 -> nms. RF-DETR -> e2e."""
    if a.family == "rfdetr":
        return "e2e"
    if a.nms != "auto":
        return a.nms
    if a.model.endswith(".pt"):
        from ultralytics import YOLO
        head = YOLO(a.model).model.model[-1]
        return "e2e" if getattr(head, "one2one_cv2", None) is not None else "nms"
    raise SystemExit("--nms e2e|nms is required for a pre-exported artifact")


def prepare(a):
    if a.runtime == "torch" or not a.model.endswith(".pt"):
        return a.model
    if a.family == "yolo":
        from ..infer.export import export_yolo
        return export_yolo(a.model, a.runtime, a.precision, a.imgsz, a.tag, a.nms)
    from ..infer.export import export_rfdetr
    return export_rfdetr(a.model, a.variant, a.tag)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--family", choices=["yolo", "rfdetr"], required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--runtime", choices=["torch", "ort", "openvino", "tflite"], default="torch")
    ap.add_argument("--precision", choices=["fp32", "fp16", "int8"], default="fp32")
    ap.add_argument("--isa", choices=["default", "avx2"], default="default")
    ap.add_argument("--split", default="val"); ap.add_argument("--out", default="results/bench")
    ap.add_argument("--tag", required=True, help="unique model name written to the matrix")
    ap.add_argument("--class-map", choices=["bdd", "coco"], required=True,
                    help="bdd: fine-tuned heads 0..7 -> ids 1..8; coco: zero-shot COCO->BDD")
    ap.add_argument("--nms", choices=["auto", "e2e", "nms"], default="auto")
    ap.add_argument("--train-imgsz", default="coco")
    ap.add_argument("--variant", default="nano"); ap.add_argument("--hw-profile", default="cpu_sim")
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--n-timed", type=int, default=100); ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--notes", default=""); ap.add_argument("--ci", action="store_true")
    ap.add_argument("--worker", action="store_true"); ap.add_argument("--artifact"); ap.add_argument("--pred-out")
    ap.add_argument("--worker-out")
    a = ap.parse_args(argv)
    if a.worker:
        return worker(a)
    a.nms = resolve_nms(a)
    run_id = f"{a.tag}_{a.runtime}_{a.precision}_{a.imgsz}_{a.isa}_{a.split}_{int(time.time())}"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    a.artifact = prepare(a)
    a.pred_out = str(out / f"{run_id}_pred.json"); a.worker_out = str(out / f"{run_id}_worker.json")
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), PYTHONPATH=os.getcwd(), PYTHONWARNINGS="ignore")
    env.pop("ONEDNN_MAX_CPU_ISA", None); env.pop("ORT_INTRA_OP_NUM_THREADS", None)
    if a.isa == "avx2":
        env["ONEDNN_MAX_CPU_ISA"] = "AVX2"
    base = [x for x in (argv or sys.argv[1:])]
    cmd = [sys.executable, "-m", "src.bench.bench", "--worker"] + base + \
          ["--artifact", a.artifact, "--pred-out", a.pred_out, "--worker-out", a.worker_out, "--nms", a.nms]
    print("worker:", " ".join(cmd[3:]), flush=True)
    r = subprocess.run(cmd, env=env)
    if r.returncode != 0:
        raise SystemExit(f"worker failed rc={r.returncode}")
    w = json.load(open(a.worker_out))
    from ..eval import evaluate
    m = evaluate(a.pred_out, f"data/pilot_s/coco/{a.split}.json", ci=a.ci)
    # sanity: a wrong model / class map shows up as ~0 AP on 'car' (the dominant class)
    if m["ap_per_class"].get("car", 0) < 0.01:
        raise SystemExit(f"SANITY FAIL: car AP={m['ap_per_class'].get('car')} -- wrong weights or --class-map "
                         f"{a.class_map}? row NOT written (preds: {a.pred_out})")
    rep = w["rep"]; med = lambda k: float(np.median([x[k] for x in rep]))
    p50s = [x["e2e_p50"] for x in rep]; spread = (max(p50s) - min(p50s)) / np.median(p50s) * 100
    infs = [x["inf_p50"] for x in rep]; spread_inf = (max(infs) - min(infs)) / np.median(infs) * 100
    td = w["thr_deploy"]; spread_dep = abs(td[0] - td[1]) / np.mean(td) * 100
    notes = a.notes
    if max(spread, spread_dep) > 5:
        notes += f"; WARNING repeat spread >5% (e2e {spread:.1f}%, deploy {spread_dep:.1f}%)"
    hw = w["input_hw"]; ta = w["threads_applied"]
    thr_txt = ";".join(f"{k}={v}" for k, v in ta.items() if k != "requested") or "torch/own"
    row = dict(model=a.tag, family=a.family, train_imgsz=a.train_imgsz, eval_imgsz=a.imgsz, runtime=a.runtime,
               precision=a.precision, hw_profile=a.hw_profile, isa=a.isa,
               mask_map=round(m["mask_map"], 4), mask_map50=round(m["mask_map50"], 4), box_map=round(m["box_map"], 4),
               ap_small=round(m["ap_small"], 4), ap_medium=round(m["ap_medium"], 4), ap_large=round(m["ap_large"], 4),
               ap_two_wheel=round(m["ap_two_wheel"], 4),
               ap_per_class_json=json.dumps({k: (None if v != v else round(v, 4)) for k, v in m["ap_per_class"].items()}),
               lat_infer_p50=round(med("inf_p50"), 1), lat_infer_p95=round(med("inf_p95"), 1),
               lat_e2e_p50=round(med("e2e_p50"), 1), lat_e2e_p95=round(med("e2e_p95"), 1),
               thr_img_s=round(w["thr"], 3), repeat_spread_pct=round(spread, 1), peak_rss_mb=round(w["rss"], 0),
               model_size_mb=round(size_mb(a.artifact), 1),
               input_shape=("1x3x%dx%d" % tuple(hw)) if hw else "?", nms=w["nms_mode"],
               threads=f"{a.threads} ({thr_txt})", deploy_conf=round(w["deploy_conf"], 2),
               thr_deploy_img_s=round(float(np.mean(td)), 3), notes=notes)
    MATRIX.parent.mkdir(parents=True, exist_ok=True)
    new = not MATRIX.exists()
    with open(MATRIX, "a", newline="") as f:
        wr = csv.DictWriter(f, COLS)
        if new: wr.writeheader()
        wr.writerow(row)
    detail = dict(row=row, worker=w, metrics=m, spread_infer_p50_pct=spread_inf, spread_deploy_pct=spread_dep,
                  args=vars(a))
    json.dump(detail, open(out / f"{run_id}_detail.json", "w"), indent=1, default=float)
    print(json.dumps({k: row[k] for k in ("model", "runtime", "isa", "input_shape", "nms", "threads", "mask_map",
                                         "box_map", "lat_infer_p50", "lat_e2e_p50", "thr_img_s", "deploy_conf",
                                         "thr_deploy_img_s", "repeat_spread_pct", "peak_rss_mb")}))
    print("mean ms:", {k: round(v, 1) for k, v in w["mean_ms"].items()}, "dets/img", round(w["mean_dets"], 1),
          "deploy dets/img", round(w["deploy_dets_per_img"], 1))


if __name__ == "__main__":
    main()
