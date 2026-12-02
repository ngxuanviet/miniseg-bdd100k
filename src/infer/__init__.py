from .base import Predictor, masks_to_rle  # noqa
def build_predictor(family, path, runtime, imgsz, class_map, threads=4, variant="nano", conf=0.001, max_det=100,
                    nms_mode="auto"):
    if family == "yolo":
        from .yolo import YoloPredictor
        return YoloPredictor(path, imgsz=imgsz, class_map=class_map, threads=threads, conf=conf, max_det=max_det,
                             nms_mode=nms_mode)
    from .rfdetr import RFDetrPredictor
    return RFDetrPredictor(path, runtime=runtime, variant=variant, class_map=class_map, threads=threads, conf=conf,
                           num_select=max_det)
