"""Export helpers (ONNX / OpenVINO) that log to results/export_matrix.csv.
Cache key = sha1 of the weights *content* (never the file name/dir) + tag + input shape + precision + nms mode;
every export dir carries a source.sha1 sidecar that is re-verified on each use."""
from __future__ import annotations
import csv, hashlib, time
from pathlib import Path
from .base import rect_hw

EXPORT_CSV = Path("results/export_matrix.csv")
HEADER = ["model", "target", "status", "seconds", "error_summary"]


def file_sha1(path, n=8) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:n] if n else h.hexdigest()


def export_dir(pt, tag, imgsz, precision, nms_mode, root="runs/export") -> Path:
    hw = "x".join(map(str, rect_hw(imgsz)))
    return Path(root) / f"{tag}_{file_sha1(pt)}_{hw}_{precision}_{nms_mode}"


def check_sidecar(d: Path, pt):
    sc = d / "source.sha1"
    if not sc.exists() or sc.read_text().strip() != file_sha1(pt, 0):
        raise RuntimeError(f"export cache {d} does not belong to {pt} (sha1 sidecar mismatch) -- refusing to reuse")


def log_export(model, target, status, seconds, err=""):
    EXPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    new = not EXPORT_CSV.exists()
    with open(EXPORT_CSV, "a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(HEADER)
        w.writerow([model, target, status, f"{seconds:.1f}", str(err).replace("\n", " ")[:300]])


def export_yolo(pt: str, runtime: str, precision: str, imgsz: int, tag: str, nms_mode: str, root="runs/export") -> str:
    """Static rectangular export (same input as torch .pt: 640 -> 384x640). runtime ort -> .onnx, openvino -> dir."""
    from ultralytics import YOLO
    pt = Path(pt)
    out = export_dir(pt, tag, imgsz, precision, nms_mode, root); half = precision == "fp16"
    if precision == "int8":
        raise NotImplementedError("int8 artifacts must be passed explicitly via --model (PTQ is done elsewhere)")
    if runtime == "ort":
        art = out / f"{tag}.onnx"; tgt = "onnx_fp32"
    elif runtime == "openvino":
        art = out / f"{tag}_openvino_model"; tgt = "openvino_fp16" if half else "openvino_fp32"
    else:
        raise ValueError(runtime)
    if art.exists():
        check_sidecar(out, pt)
        return str(art)
    out.mkdir(parents=True, exist_ok=True)
    (out / "source.sha1").write_text(file_sha1(pt, 0))
    t = time.time()
    try:
        m = YOLO(str(pt))
        kw = {"nms": False} if nms_mode == "e2e" else {}
        src = Path(m.export(format="onnx" if runtime == "ort" else "openvino", imgsz=list(rect_hw(imgsz)), half=half,
                            dynamic=False, simplify=True, **kw))
        if src != art:
            import shutil
            if art.exists(): shutil.rmtree(art) if art.is_dir() else art.unlink()
            shutil.move(str(src), str(art))
        log_export(f"{tag}@{imgsz}[{nms_mode}]", tgt, "ok", time.time() - t)
    except Exception as e:
        log_export(f"{tag}@{imgsz}[{nms_mode}]", tgt, "fail", time.time() - t, repr(e))
        raise
    return str(art)


def export_rfdetr(pt: str, variant: str, tag: str, root="runs/export") -> str:
    """ONNX export via rfdetr's own exporter; OpenVINO reads the ONNX directly."""
    import rfdetr
    from .rfdetr import CLASSES
    pt = Path(pt); out = Path(root) / f"{tag}_{file_sha1(pt)}_rfdetr_{variant}"
    cached = list(out.glob("*.onnx")) if out.exists() else []
    if cached:
        check_sidecar(out, pt)
        return str(cached[0])
    out.mkdir(parents=True, exist_ok=True)
    (out / "source.sha1").write_text(file_sha1(pt, 0))
    t = time.time()
    try:
        m = getattr(rfdetr, CLASSES[variant])(pretrain_weights=str(pt))
        p = m.export(output_dir=str(out), format="onnx", verbose=False)
        log_export(tag, "onnx_fp32", "ok", time.time() - t)
        return str(p)
    except Exception as e:
        log_export(tag, "onnx_fp32", "fail", time.time() - t, repr(e))
        raise
