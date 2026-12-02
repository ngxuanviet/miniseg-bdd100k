"""Export helpers (ONNX / OpenVINO) that log to results/export_matrix.csv."""
from __future__ import annotations
import csv, os, time, traceback
from pathlib import Path

EXPORT_CSV = Path("results/export_matrix.csv")
HEADER = ["model", "target", "status", "seconds", "error_summary"]


def log_export(model, target, status, seconds, err=""):
    EXPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    new = not EXPORT_CSV.exists()
    with open(EXPORT_CSV, "a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(HEADER)
        w.writerow([model, target, status, f"{seconds:.1f}", str(err).replace("\n", " ")[:300]])


def export_yolo(pt: str, runtime: str, precision: str, imgsz: int, out_root="runs/export") -> str:
    """Return artifact path for runtime in {ort -> .onnx, openvino -> _openvino_model dir}."""
    from ultralytics import YOLO
    pt = Path(pt); tag = f"{pt.stem}_{imgsz}_{precision}"
    out = Path(out_root) / tag; out.mkdir(parents=True, exist_ok=True)
    half = precision == "fp16"
    if precision == "int8":
        raise NotImplementedError("int8 artifacts must be passed explicitly via --model (PTQ is done elsewhere)")
    if runtime == "ort":
        art = out / f"{pt.stem}.onnx"; tgt = "onnx_fp32"
    elif runtime == "openvino":
        art = out / f"{pt.stem}_openvino_model"; tgt = "openvino_fp16" if half else "openvino_fp32"
    else:
        raise ValueError(runtime)
    if art.exists(): return str(art)
    t = time.time()
    try:
        m = YOLO(str(pt))
        src = m.export(format="onnx" if runtime == "ort" else "openvino", imgsz=imgsz, half=half, dynamic=False,
                       simplify=True)
        src = Path(src)
        if src != art:
            import shutil
            if art.exists(): shutil.rmtree(art) if art.is_dir() else art.unlink()
            shutil.move(str(src), str(art))
        log_export(pt.stem + f"@{imgsz}", tgt, "ok", time.time() - t)
    except Exception as e:
        log_export(pt.stem + f"@{imgsz}", tgt, "fail", time.time() - t, repr(e))
        raise
    return str(art)


def export_rfdetr(pt: str, variant: str, out_root="runs/export") -> str:
    """ONNX export via rfdetr's own exporter; OpenVINO reads the ONNX directly."""
    import rfdetr
    from .rfdetr import CLASSES
    pt = Path(pt); out = Path(out_root) / f"rfdetr_{pt.stem}"
    cached = list(out.glob("*.onnx")) if out.exists() else []
    if cached: return str(cached[0])
    t = time.time()
    try:
        m = getattr(rfdetr, CLASSES[variant])(pretrain_weights=str(pt))
        p = m.export(output_dir=str(out), format="onnx", verbose=False)
        log_export(pt.stem, "onnx_fp32", "ok", time.time() - t)
        return str(p)
    except Exception as e:
        log_export(pt.stem, "onnx_fp32", "fail", time.time() - t, repr(e))
        raise
