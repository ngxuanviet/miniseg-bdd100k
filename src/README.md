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
   --runtime torch|ort|openvino --precision fp32 --isa default|avx2 --split val [--class-map coco|ft] \
   [--tag NAME --train-imgsz 640 --notes "..."] [--ci]
```
A `.pt` + non-torch runtime is exported automatically to `runs/export/`. A worker subprocess (with
`ONEDNN_MAX_CPU_ISA=AVX2` if `--isa avx2`; effective for OpenVINO only) does warm-up 20, 3x100 timed
runs, then the full pass over the split; the parent evaluates and appends a row to `results/matrix.csv`.
Details per run: `results/bench/*_detail.json` (+ predictions json). Run benches one at a time.

## Report (`src/report`)
`.venv/bin/python -m src.report.pareto` -> `reports/assets/pareto_<hw>_<isa>.png` (Pareto front + SLA 3 img/s).
