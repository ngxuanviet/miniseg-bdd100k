"""Force explicit thread counts for ORT / OpenVINO sessions created inside ultralytics (which ignores our settings)."""
APPLIED = {}


def pin_threads(n: int):
    import onnxruntime as ort
    if not getattr(ort.InferenceSession, "_pilot_patched", False):
        orig = ort.InferenceSession

        class Pinned(orig):
            _pilot_patched = True

            def __init__(self, path, sess_options=None, *a, **k):
                so = sess_options or ort.SessionOptions()
                so.intra_op_num_threads = n; so.inter_op_num_threads = 1
                super().__init__(path, so, *a, **k)
                APPLIED["ort_intra"] = self.get_session_options().intra_op_num_threads
        ort.InferenceSession = Pinned
    import openvino as ov
    if not getattr(ov.Core, "_pilot_patched", False):
        orig_c = ov.Core.compile_model

        def compile_model(self, *a, **k):
            cfg = dict(k.get("config") or {})
            cfg["INFERENCE_NUM_THREADS"] = n; cfg.setdefault("PERFORMANCE_HINT", "LATENCY")
            k["config"] = cfg
            cm = orig_c(self, *a, **k)
            try:
                APPLIED["ov_threads"] = int(cm.get_property("INFERENCE_NUM_THREADS"))
            except Exception:
                pass
            return cm
        ov.Core.compile_model = compile_model; ov.Core._pilot_patched = True
