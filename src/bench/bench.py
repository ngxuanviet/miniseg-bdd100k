"""Benchmark CLI (spec section 5). Parent process prepares artifact, launches an isolated worker subprocess
(env set for ISA mode), then evaluates predictions and appends a row to results/matrix.csv.

python -m src.bench.bench --model runs/weights/yolo26n-seg.pt --family yolo --imgsz 640 --runtime ort \
       --precision fp32 --isa default --split val --class-map coco --notes "zero-shot COCO pretrained"
"""
from __future__ import annotations
import argparse, csv, json, os, resource, subprocess, sys, threading, time
from pathlib import Path
import numpy as np

COLS = ("model,family,train_imgsz,eval_imgsz,runtime,precision,hw_profile,isa,mask_map,mask_map50,box_map,ap_small,"
        "ap_medium,ap_large,ap_two_wheel,ap_per_class_json,lat_infer_p50,lat_infer_p95,lat_e2e_p50,lat_e2e_p95,"
        "thr_img_s,repeat_spread_pct,peak_rss_mb,model_size_mb,notes").split(",")
MATRIX = Path("results/matrix.csv")


def size_mb(p):
    p = Path(p)
    if p.is_dir():
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6
    return p.stat().st_size / 1e6


def pct(x, q): return float(np.percentile(x, q))


# ----------------------------------------------------------------------------- worker
def worker(a):
    import psutil
    from ..infer import build_predictor
    proc = psutil.Process(); peak = [0]; stop = threading.Event()

    def sampler():
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss); time.sleep(0.05)
    threading.Thread(target=sampler, daemon=True).start()

    gt = json.load(open(f"data/pilot_s/coco/{a.split}.json"))
    imgs = gt["images"]; root = Path(f"data/pilot_s/images/{a.split}")
    paths = [str(root / i["file_name"]) for i in imgs]
    P = build_predictor(a.family, a.artifact, a.runtime, a.imgsz, a.class_map, threads=a.threads,
                        variant=a.variant, conf=a.conf)
    # warm-up (20) on the last images
    for p in paths[-20:]: P.predict_path(p)
    bench_paths = paths[:a.n_timed]
    rep = []
    sums = {k: [] for k in ("decode", "pre", "infer", "post", "rle")}
    ndet = []
    for r in range(a.repeats):
        e2e, inf = [], []
        for p in bench_paths:
            t = time.perf_counter(); out = P.predict_path(p); e2e.append((time.perf_counter() - t) * 1e3)
            inf.append(P.timings["infer"]); ndet.append(len(out))
            for k in sums: sums[k].append(P.timings[k])
        rep.append(dict(e2e_p50=pct(e2e, 50), e2e_p95=pct(e2e, 95), inf_p50=pct(inf, 50), inf_p95=pct(inf, 95)))
    # full pass (throughput + predictions)
    preds = []; t0 = time.perf_counter()
    for im, p in zip(imgs, paths):
        for d in P.predict_path(p):
            preds.append(dict(image_id=im["id"], category_id=d["category_id"], score=d["score"], bbox=d["bbox"],
                              segmentation=d["segmentation_rle"]))
    wall = time.perf_counter() - t0
    stop.set()
    rss = max(peak[0], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024) / 1e6
    Path(a.pred_out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(preds, open(a.pred_out, "w"))
    json.dump(dict(rep=rep, thr=len(imgs) / wall, wall=wall, n=len(imgs), rss=rss,
                   mean_ms={k: float(np.mean(v)) for k, v in sums.items()},
                   mean_dets=float(np.mean(ndet)), isa_env=os.environ.get("ONEDNN_MAX_CPU_ISA"),
                   n_preds=len(preds)), open(a.worker_out, "w"))


# ----------------------------------------------------------------------------- parent
def prepare(a):
    if a.runtime == "torch" or not a.model.endswith(".pt"):
        return a.model
    if a.family == "yolo":
        from ..infer.export import export_yolo
        return export_yolo(a.model, a.runtime, a.precision, a.imgsz)
    from ..infer.export import export_rfdetr
    return export_rfdetr(a.model, a.variant)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--family", choices=["yolo", "rfdetr"], required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--runtime", choices=["torch", "ort", "openvino", "tflite"], default="torch")
    ap.add_argument("--precision", choices=["fp32", "fp16", "int8"], default="fp32")
    ap.add_argument("--isa", choices=["default", "avx2"], default="default")
    ap.add_argument("--split", default="val"); ap.add_argument("--out", default="results/bench")
    ap.add_argument("--tag", help="model name for the matrix (default: model file stem)")
    ap.add_argument("--train-imgsz", default="coco"); ap.add_argument("--class-map", choices=["coco", "ft"])
    ap.add_argument("--variant", default="nano"); ap.add_argument("--hw-profile", default="cpu_sim")
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--n-timed", type=int, default=100); ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--notes", default=""); ap.add_argument("--ci", action="store_true")
    ap.add_argument("--worker", action="store_true"); ap.add_argument("--artifact"); ap.add_argument("--pred-out")
    ap.add_argument("--worker-out")
    a = ap.parse_args(argv)
    if a.worker:
        return worker(a)
    if a.class_map is None:
        a.class_map = "coco" if "weights" in Path(a.model).parts else "ft"
    tag = a.tag or Path(a.model).stem
    run_id = f"{tag}_{a.runtime}_{a.precision}_{a.imgsz}_{a.isa}_{a.split}_{int(time.time())}"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    a.artifact = prepare(a)
    a.pred_out = str(out / f"{run_id}_pred.json"); a.worker_out = str(out / f"{run_id}_worker.json")
    env = dict(os.environ, ORT_INTRA_OP_NUM_THREADS=str(a.threads), OMP_NUM_THREADS=str(a.threads),
               PYTHONPATH=os.getcwd(), PYTHONWARNINGS="ignore")
    env.pop("ONEDNN_MAX_CPU_ISA", None)
    if a.isa == "avx2":
        env["ONEDNN_MAX_CPU_ISA"] = "AVX2"
    cmd = [sys.executable, "-m", "src.bench.bench", "--worker"] + [x for x in (argv or sys.argv[1:])] + \
          ["--artifact", a.artifact, "--pred-out", a.pred_out, "--worker-out", a.worker_out, "--class-map", a.class_map]
    print("worker:", " ".join(cmd[3:]), flush=True)
    r = subprocess.run(cmd, env=env)
    if r.returncode != 0:
        raise SystemExit(f"worker failed rc={r.returncode}")
    w = json.load(open(a.worker_out))
    from ..eval import evaluate
    m = evaluate(a.pred_out, f"data/pilot_s/coco/{a.split}.json", ci=a.ci)
    rep = w["rep"]; med = lambda k: float(np.median([x[k] for x in rep]))
    p50s = [x["e2e_p50"] for x in rep]
    spread = (max(p50s) - min(p50s)) / np.median(p50s) * 100
    infs = [x["inf_p50"] for x in rep]; spread_inf = (max(infs) - min(infs)) / np.median(infs) * 100
    row = dict(model=tag, family=a.family, train_imgsz=a.train_imgsz, eval_imgsz=a.imgsz, runtime=a.runtime,
               precision=a.precision, hw_profile=a.hw_profile, isa=a.isa,
               mask_map=round(m["mask_map"], 4), mask_map50=round(m["mask_map50"], 4), box_map=round(m["box_map"], 4),
               ap_small=round(m["ap_small"], 4), ap_medium=round(m["ap_medium"], 4), ap_large=round(m["ap_large"], 4),
               ap_two_wheel=round(m["ap_two_wheel"], 4),
               ap_per_class_json=json.dumps({k: (None if v != v else round(v, 4)) for k, v in m["ap_per_class"].items()}),
               lat_infer_p50=round(med("inf_p50"), 1), lat_infer_p95=round(med("inf_p95"), 1),
               lat_e2e_p50=round(med("e2e_p50"), 1), lat_e2e_p95=round(med("e2e_p95"), 1),
               thr_img_s=round(w["thr"], 3), repeat_spread_pct=round(spread, 1), peak_rss_mb=round(w["rss"], 0),
               model_size_mb=round(size_mb(a.artifact), 1), notes=a.notes)
    MATRIX.parent.mkdir(parents=True, exist_ok=True)
    new = not MATRIX.exists()
    with open(MATRIX, "a", newline="") as f:
        wr = csv.DictWriter(f, COLS)
        if new: wr.writeheader()
        wr.writerow(row)
    detail = dict(row=row, worker=w, metrics=m, spread_infer_p50_pct=spread_inf, args=vars(a))
    json.dump(detail, open(out / f"{run_id}_detail.json", "w"), indent=1, default=float)
    print(json.dumps({k: row[k] for k in ("model", "runtime", "isa", "mask_map", "box_map", "ap_two_wheel", "lat_infer_p50",
                                         "lat_e2e_p50", "thr_img_s", "repeat_spread_pct", "peak_rss_mb")}))
    print("mean ms:", {k: round(v, 1) for k, v in w["mean_ms"].items()}, "dets/img", round(w["mean_dets"], 1))


if __name__ == "__main__":
    main()
