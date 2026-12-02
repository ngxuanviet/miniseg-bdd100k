# Local env (cpu_sim) — Pilot-S A1 (Infra)

Date: 2026-12-02 (UTC 08:41–08:49). Host: Xeon Platinum 8171M, 4 vCPU, AVX-512 (no VNNI/AMX), 7.8 GB RAM, no GPU. Python 3.12.3, venv `.venv`.

## Package versions

| Package | Version | Status |
|---|---|---|
| torch | 2.15.0+cpu | OK (CPU build, `cuda=False` after rfdetr install) |
| torchvision | 0.29.2+cpu | OK |
| ultralytics | 8.4.225 | OK |
| onnx | 1.23.2 | OK |
| onnxslim | 0.1.99 | OK |
| onnxruntime | 1.32.0 | OK |
| openvino | 2026.5.0 | OK |
| nncf | 3.5.0 | OK |
| pycocotools | 2.0.11 | OK |
| opencv-python-headless | 5.1.0.95 | OK (see issue 1) |
| psutil | 7.2.2 | OK |
| pandas | 3.1.2 | OK |
| matplotlib | 3.11.2 | OK |
| ai-edge-litert | 2.4.1 | OK (tflite-runtime not needed; not installed) |
| rfdetr | 1.12.1 | OK |
| numpy / transformers | 2.5.4 / 5.25.0 | pulled as deps |

Not installed locally by design: full tensorflow (TFLite export goes to Kaggle).

## Failures and fixes
1. **opencv-python + libGL**: `ultralytics` depends on `opencv-python` (GUI build), which fails with `ImportError: libGL.so.1` on this image. Fix that worked: `pip uninstall -y opencv-python opencv-python-headless` then `pip install --force-reinstall --no-deps opencv-python-headless`. Keep only the headless build in this venv.
2. No other install failures. Installing `rfdetr` did not pull a CUDA torch (verified after install).

## Model availability
- **Ultralytics YOLO segmentation weights** (download from `github.com/ultralytics/assets/releases/download/v8.4.0/`): `yolo26{n,s,m,l,x}-seg.pt` and `yolo11{n,s,m,l,x}-seg.pt` all return HTTP 200 (HEAD). Downloaded and loaded OK: `yolo26n-seg` (6.4 MB), `yolo11n-seg` (5.9 MB), `yolo26m-seg` (54.8 MB, teacher). Stored in `runs/weights/`.
- **RF-DETR segmentation classes** in rfdetr 1.12.1: `RFDETRSeg2XLarge`, `RFDETRSegLarge`, `RFDETRSegMedium`, `RFDETRSegNano`, `RFDETRSegPreview`, `RFDETRSegSmall`, `RFDETRSegXLarge`. Note: no `RFDETRSegXXLarge` class; the weights file list has `rf-detr-seg-xxlarge.pt`, but the class is `RFDETRSeg2XLarge`. Nano and Medium instantiated and downloaded OK (MD5 validated): `rf-detr-seg-nano.pt` (128 MB), `rf-detr-seg-medium.pt` (137 MB). Copies in `runs/weights/` (143 MB and 135 MB files; cache in `~/.roboflow/models/`, 265 MB total).
- RF-DETR weights URLs use `repo.roboflow.com/rfdetr/<name>.pt`. HEAD requests return 403 for most names, but the real GET download worked, so the HEAD check is unreliable here. `rf-detr-seg-preview.pt` returns 200 on HEAD.

## Smoke test (yolo26n-seg, imgsz 640, CPU)
- Predict on `bus.jpg` (ultralytics asset): 5 boxes, masks (5, 640, 480), 2.2 s including warm-up.
- ONNX export (opset 18, onnxslim): OK, 3.1 s, 10.7 MB → `runs/smoke/yolo26n-seg.onnx`.
- OpenVINO FP32 export: OK, 4.2 s, 10.9 MB → `runs/smoke/yolo26n-seg_openvino_model/`.
- ONNX Runtime (CPU EP) run: OK, outputs (1,116,8400), (1,32,160,160).
- OpenVINO run (CPU, 4 threads): OK, same output shapes.

## ISA findings (task T0.ISA)
Random 1×3×640×640 input, batch 1, 20 warm-up + 100 timed runs, p50 / p95 ms, separate processes:

| Runtime | Default | `ONEDNN_MAX_CPU_ISA=AVX2` | Effect |
|---|---|---|---|
| OpenVINO CPU (FP32) | 90.0 / 104.9 (rerun 90.7 / 109.9) | 129.3 / 162.0 | **Slower ~43%**. Cap is effective |
| ONNX Runtime (MLAS) | 63.9 / 77.3 (first run 60.4 / 73.1) | 63.1 / 104.7 | No change (within noise), as expected |

- OpenVINO `OPTIMIZATION_CAPABILITIES`: `WINOGRAD, FP32, INT8, BIN, EXPORT_IMPORT`. Device `Intel(R) Xeon(R) Platinum 8171M CPU @ 2.60GHz`.
- Evidence for the mechanism: `ONEDNN_VERBOSE=1` reports `isa: Intel AVX-512 with AVX512BW, AVX512VL, and AVX512DQ extensions` by default and `isa: Intel AVX2` with the env var set. The env var must be set before the process starts (oneDNN reads it at init).
- No OpenVINO-level ISA property was found; the only control is `ONEDNN_MAX_CPU_ISA`, read from the environment.
- ORT ignores `ONEDNN_MAX_CPU_ISA` (MLAS dispatches on CPU features). So the `isa=avx2` profile is valid only for OpenVINO here. For ORT it would need a different knob, not found.

## Network findings (hosts needed)
- `download.pytorch.org` (and `download-r2.pytorch.org` redirect) for the CPU torch wheel.
- PyPI (default index) for all other packages.
- `github.com` (release assets, redirects to objects): ultralytics weights.
- `repo.roboflow.com`: RF-DETR weights.
- No Hugging Face or `storage.googleapis.com` access was needed for these steps.

## Disk and RAM (after install)
- `.venv`: 2.5 GB.
- Disk free: 40 GB of 50 GB (16% used).
- RAM after installs and runs: 7.9 GB total, about 6.3 GB available.
- `runs/weights` 330 MB, `runs/smoke` 22 MB, `~/.roboflow/models` 265 MB.

## Artifacts
- `runs/weights/`: yolo26n-seg.pt, yolo26m-seg.pt, yolo11n-seg.pt, yolo26n-seg.onnx, yolo26n-seg_openvino_model/, rf-detr-seg-nano.pt, rf-detr-seg-medium.pt.
- `runs/smoke/`: bus.jpg, yolo26n-seg.onnx, yolo26n-seg_openvino_model/.
- Not committed (`runs/` is gitignored by extension).
