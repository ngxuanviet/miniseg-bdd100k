import pytest
from src.infer.export import export_dir, check_sidecar, file_sha1


def test_same_filename_different_content_gets_different_cache(tmp_path):
    a = tmp_path / "run_a" / "weights"; b = tmp_path / "run_b" / "weights"
    a.mkdir(parents=True); b.mkdir(parents=True)
    (a / "best.pt").write_bytes(b"model A"); (b / "best.pt").write_bytes(b"model B")
    da = export_dir(a / "best.pt", "t", 640, "fp32", "e2e"); db = export_dir(b / "best.pt", "t", 640, "fp32", "e2e")
    assert da != db and file_sha1(a / "best.pt") in str(da)


def test_wrong_model_sidecar_rejected(tmp_path):
    pt = tmp_path / "best.pt"; pt.write_bytes(b"model A")
    d = tmp_path / "exp"; d.mkdir(); (d / "source.sha1").write_text(file_sha1(pt, 0))
    check_sidecar(d, pt)
    pt.write_bytes(b"model B (retrained, same name)")
    with pytest.raises(RuntimeError):
        check_sidecar(d, pt)
