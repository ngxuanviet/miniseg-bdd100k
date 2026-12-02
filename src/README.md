# Pilot-S harness (src/)

Run everything from the project root with `.venv/bin/python -m ...` (cwd = project root).

## Eval (`src/eval`)
```
.venv/bin/python -m src.eval.coco_eval --pred preds.json --gt data/pilot_s/coco/val.json [--ci] [--out m.json]
```
```python
from src.eval import evaluate
m = evaluate("preds.json", "data/pilot_s/coco/val.json", ci=True)   # mask/box mAP, AP S/M/L, per class, ap_two_wheel, 95% bootstrap CI
```
Predictions = COCO results (image_id, category_id 1..8, score, bbox xywh, segmentation = RLE at 1280x720).
`--ci` / `ci=True`: 200 resamples, **cluster bootstrap by video prefix** (name before `-`) as `ci95`, image-level as `ci95_image`.
`select_conf(pred, tune.json)` gives the deploy threshold (max F1 @ mask IoU 0.5).
Filters applied inside: score >= 0.001, top-100 per image. `ap_two_wheel` = mean AP(rider, motorcycle, bicycle),
NaN classes (no GT) skipped and listed in `ap_two_wheel_skipped`. Unit tests: `.venv/bin/python -m pytest tests -q`.

## Predictors (`src/infer`)
`build_predictor(family, path, runtime, imgsz, class_map)`; `Predictor.predict(img_bgr)` ->
`[dict(category_id, score, bbox xywh, segmentation_rle)]`, `.timings` = ms for decode/pre/infer/post/rle.
`class_map`: `coco` (zero-shot COCO->BDD, no rider) or `ft` (fine-tuned slot i -> category_id i+1).
YOLO: ultralytics AutoBackend (.pt/.onnx/_openvino_model/.tflite/.engine). RF-DETR: torch / ort / openvino
(own numpy pre/post, ONNX from rfdetr's exporter; OpenVINO reads the ONNX directly).
Exports: `src/infer/export.py` (logs to results/export_matrix.csv).

## Bench (`src/bench`)
```
.venv/bin/python -m src.bench.bench --model runs/weights/yolo26n-seg.pt --family yolo --imgsz 640 \
   --runtime torch|ort|openvino --precision fp32 --isa default|avx2 --split val \
   --tag yolo26n-seg --class-map coco|bdd [--nms auto|e2e|nms] [--train-imgsz 640 --notes "..."] [--ci]
```
- `--tag` and `--class-map` are **mandatory** (never inferred from path/file name). `bdd` = fine-tuned heads 0..7 -> category 1..8;
  `coco` = zero-shot COCO->BDD (no rider). The parent aborts (row not written) if car AP < 0.01 (wrong weights / class map).
- A `.pt` + non-torch runtime is exported automatically to `runs/export/<tag>_<sha1(weights)[:8]>_<H>x<W>_<prec>_<nms>/`
  (cache key = weights content hash; `source.sha1` sidecar verified on reuse) with the **same rectangular input as torch**
  (640 -> 384x640, 960 -> 544x960). Actual input shape goes to matrix column `input_shape`.
- `nms`: YOLO26 (has one2one head) runs NMS-free `e2e` (`predict(nms=False)` for .pt, `export(nms=False)` for ONNX/OV);
  YOLO11 runs `nms`; RF-DETR `e2e`. Single-label predict (model.val uses multi_label NMS and its own padding -> higher numbers).
- Threads: explicit 4 for torch, rfdetr ORT/OV and (via `src/infer/threads.py`) ultralytics ORT/OV; applied values in `threads`.
- A worker subprocess (with `ONEDNN_MAX_CPU_ISA=AVX2` if `--isa avx2`; effective for OpenVINO only) does warm-up 20, 3x100
  timed runs, the eval-conf (0.001) full pass (`thr_img_s`), then a tune pass -> `deploy_conf` (max F1 @ mask IoU 0.5) and two
  passes over the split at that conf (`thr_deploy_img_s`). Spread > 5% is flagged in `notes`.
- Parent evaluates (`--ci` = video-cluster bootstrap CI) and appends to `results/matrix.csv`. Per-run details:
  `results/bench/*_detail.json`. Old (v0, superseded) rows: `results/matrix_v0.csv`, `results/bench_v0/`. Run one bench at a time.

## Report (`src/report`)
`.venv/bin/python -m src.report.pareto` -> `reports/assets/pareto_<hw>_<isa>.png` (Pareto front + SLA 3 img/s).
