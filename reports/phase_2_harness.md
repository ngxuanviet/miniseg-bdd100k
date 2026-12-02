# GĐ2 — Harness eval/infer/bench (Pilot-S)

## Mục tiêu
Dựng bộ đo duy nhất (T2.1–T2.4): `src/eval` (pycocotools, bootstrap CI), `src/infer` (Predictor chung YOLO + RF-DETR; torch/ORT/OpenVINO), `src/bench` (CLI đo latency/throughput/RSS + ghi `results/matrix.csv`), `src/report/pareto.py`. Kiểm chứng bằng trọng số COCO pretrained (zero-shot) và đối chiếu eval với `ultralytics val`. Hướng dẫn chạy: `src/README.md`.

## Đã làm
| task_id | mô tả | trạng thái | thời gian | GPU-phút |
|---|---|---|---|---|
| T2.1 | `src/eval/coco_eval.py`: mask+box mAP, AP S/M/L, AP từng lớp, `ap_two_wheel` (bỏ lớp NaN, ghi tên), bootstrap ảnh 200 lần; `tests/test_eval.py` (GT-as-pred mAP>0.99; AP bootstrap nhanh khớp COCOeval tới 1e-9) | auto | ~18 ph | 0 |
| T2.2 | `src/infer`: `Predictor` (+`timings` decode/pre/infer/post/rle), `YoloPredictor` (ultralytics AutoBackend), `RFDetrPredictor` (torch/ORT/OV, numpy pre/post), map lớp `coco`→BDD / `ft` | intervened (RLE chậm 1.4 s/ảnh → sửa; resize uint8→float32 cho khớp rfdetr) | ~25 ph | 0 |
| T2.3 | `src/bench/bench.py`: worker subprocess (đặt `ONEDNN_MAX_CPU_ISA` trước khi import), warm-up 20, 3×100, full pass, eval ở process cha, RSS (thread psutil 50 ms ∪ ru_maxrss), tự export ONNX/OV (`results/export_matrix.csv`) | auto | ~20 ph | 0 |
| T2.4 | 10 bench zero-shot + 1 chạy lặp + 1 bench conf 0.25 + validate runner RF-DETR + crosscheck ultralytics | auto / intervened (crosscheck) | ~2 h (phần lớn chờ bench, ~4 ph/lần) | 0 |

## Thiết kế harness
- **Một pipeline cho mọi runtime**: ảnh → `cv2.imread` (decode) → pre → forward → post → mask về 1280×720 → RLE (`pycocotools`, chuỗi `counts`). YOLO dùng `retina_masks=True` (mask upsample logit trực tiếp lên kích thước gốc; có assert shape = ảnh gốc) — trung thực hơn mask 160×160 phóng to.
- RF-DETR: pre = BGR→RGB, bilinear half-pixel float32 (vuông 312 cho nano, không letterbox), ImageNet mean/std; post = sigmoid, top-100 trên (Q×C), ngưỡng, hộp cxcywh→pixel, mask logit 78×78 bilinear lên 1280×720 `>0` (đúng `PostProcess` của rfdetr). ONNX xuất bằng `RFDETR.export(format="onnx")`; OpenVINO đọc thẳng ONNX (không cần `rfdetr[openvino]`).
- Thời gian: `lat_infer` = chỉ forward (YOLO: `Results.speed['inference']`; RF-DETR: quanh `session.run`/`infer`); `lat_e2e` = decode→RLE đo bằng đồng hồ tường; `thr_img_s` = 200 ảnh val, batch 1, 4 thread, **conf 0.001, max_det 100** (cùng setting eval; xem "phát hiện" bên dưới). `repeat_spread_pct` = (max−min)/median của p50 lat_e2e qua 3 lần lặp; spread của lat_infer nằm trong `results/bench/*_detail.json`.
- Mỗi lần bench = 1 subprocess riêng (ISA, RSS sạch); eval chạy ở process cha để RSS không tính pycocotools. Chạy từng bench một (4 vCPU).
- Chi tiết mỗi lần chạy (breakdown ms, số det/ảnh, predictions JSON): `results/bench/`.

## Kết quả số
Nguồn: `results/matrix.csv`, `results/bench/*_detail.json`. val 200 ảnh, cpu_sim, 4 thread, conf 0.001. Mask mAP là 0..1 (0.1245 = 12.45 điểm).

| model (zero-shot COCO→BDD) | runtime | isa | mask mAP | mask mAP50 | box mAP | ap_two_wheel | lat_infer p50/p95 ms | lat_e2e p50/p95 ms | thr img/s | spread % | RSS MB | size MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo26n-seg@640 | torch | default | 0.1245 | 0.2039 | 0.1477 | 0.0397 | 72.5 / 87.9 | 312 / 381 | 3.276 | 0.6 | 792 | 6.7 |
| yolo26n-seg@640 (lặp lại) | torch | default | 0.1245 | 0.2039 | 0.1477 | 0.0397 | 75.1 / 91.9 | 323 / 379 | 3.194 | 0.9 | 787 | 6.7 |
| yolo26n-seg@640 | ORT | default | 0.1238 | 0.2033 | 0.1476 | 0.0381 | 74.5 / 91.6 | 410 / 487 | 2.532 | 1.3 | 904 | 11.2 |
| yolo26n-seg@640 | ORT | avx2 | 0.1238 | 0.2033 | 0.1476 | 0.0381 | 72.6 / 89.4 | 411 / 491 | 2.510 | 3.1 | 903 | 11.2 |
| yolo26n-seg@640 | OpenVINO | default | 0.1238 | 0.2033 | 0.1476 | 0.0381 | 90.4 / 111.3 | 399 / 476 | 2.593 | 3.2 | 885 | 11.4 |
| yolo26n-seg@640 | OpenVINO | avx2 | 0.1238 | 0.2033 | 0.1476 | 0.0381 | 132.5 / 168.0 | 446 / 516 | 2.319 | 1.3 | 885 | 11.4 |
| rfdetr-seg-nano@312 | torch | default | 0.1469 | 0.2523 | 0.1913 | 0.0499 | 295 / 352 | 574 / 663 | 1.713 | 1.8 | 918 | 134.5 |
| rfdetr-seg-nano@312 | ORT | default | 0.1469 | 0.2523 | 0.1913 | 0.0499 | 294 / 348 | 591 / 668 | 1.697 | 0.6 | 1543 | 122.8 |
| rfdetr-seg-nano@312 | OpenVINO | default | 0.1469 | 0.2523 | 0.1913 | 0.0499 | 340 / 409 | 618 / 722 | 1.637 | 4.9 | 698 | 122.8 |
| rfdetr-seg-nano@312 | OpenVINO | avx2 | 0.1469 | 0.2523 | 0.1913 | 0.0499 | 522 / 610 | 816 / 924 | 1.225 | 2.1 | 704 | 122.8 |
| y26n_640 fine-tuned (15 ep, Kaggle) | torch | default | 0.1076 | 0.1920 | 0.1243 | 0.0180 | 70.1 | 368 | 2.696 | 1.3 | 798 | 6.7 |
| yolo26n-seg@640 zero-shot, **conf 0.25** (mAP không so sánh được) | torch | default | 0.1103 | – | 0.1256 | – | 67.5 | **94** | **9.478** | 8.6 | 514 | 6.7 |

AP S/M/L và AP từng lớp: cột trong `results/matrix.csv`. Zero-shot yolo26n: S 0.027 / M 0.181 / L 0.356; rfdetr nano: S 0.021 / M 0.185 / L 0.434. Không có "rider" nên AP rider = 0 là đương nhiên (zero-shot).

**Kiểm chứng**
- *Lặp lại*: cùng cấu hình (yolo26n torch) chạy 2 lần: thr 3.276 vs 3.194 img/s = lệch 2.5 % (< 5 %); mAP giống hệt (xác định). Spread trong một bench 0.6–4.9 %.
- *Torch vs ORT vs OV, cùng model*: RF-DETR: mAP **giống nhau đến 4 chữ số** (cùng code pre/post, chỉ khác forward). Runner so với `RFDETR.predict()` gốc trên 10 ảnh val (ngưỡng 0.3, 77 det): cả 77 khớp; IoU hộp trung bình 0.99999 (min 0.9998), IoU mask TB 1.0000 (min 0.9992), |Δscore| TB 2.6e-6, max 1.9e-5 (`results/rfdetr_validation.json`). YOLO: torch 0.1245 vs ORT/OV 0.1238 (−0.07 điểm; ap_two_wheel 0.0397→0.0381). Nguyên nhân: `.pt` dùng letterbox chữ nhật tối thiểu 384×640, còn ONNX/OV export tĩnh 640×640 (đệm vuông) nên đầu vào khác → điểm số hơi khác; ORT và OV khớp nhau tuyệt đối (cùng đầu vào). Trong ngưỡng ~0.5.
- *Eval vs ultralytics val* (spec §4: ≤0.2): xem phần riêng dưới; **bộ đo (metric) khớp ≤0.15 điểm, nhưng chạy `model.val` cho số cao hơn pipeline predict 1.4–2.4 điểm** do khác đầu vào mô hình, không do metric.
- Test đơn vị: GT-as-prediction → mask/box mAP > 0.99 (`tests/test_eval.py`, 3 passed).

### Cross-check eval vs `ultralytics val` (y26n_640, val200, imgsz 640, conf 0.001, max_det 100)
Nguồn: `results/crosscheck_eval.json`.

| | mask mAP | box mAP | mask mAP50 | box mAP50 |
|---|---|---|---|---|
| eval của ta trên predictions của harness (predict) | 0.1076 | 0.1243 | 0.1920 | 0.2179 |
| ultralytics `val` (nội bộ) | 0.1211 (0.1244 khi `save_json=True`) | 0.1480 | 0.2141 | 0.2364 |
| **eval của ta trên predictions.json do ultralytics val xuất** | 0.1242 | 0.1494 | 0.2150 | 0.2420 |

- Cùng một tập prediction, eval của ta và của ultralytics lệch **0.01 điểm (mask)**, **0.14 điểm (box)** → metric đạt yêu cầu ≤0.2. (Box lệch 0.14 do cách nội suy/ghép của ultralytics khác COCOeval; ultralytics mask mAP tự nó đổi 0.1211→0.1244 khi bật `save_json`, tức khác nhau ~0.3 giữa hai đường tính mask của chính nó.)
- Khoảng cách 1.4–2.4 điểm nằm ở **predictions**: `model.val` dùng dataloader `rect` với pad=0.5 → ảnh vào mạng 384×**672** (đệm 16 px mỗi bên), còn `predict` cho 384×640. Mô phỏng (resize 640×360 INTER_AREA + đệm 114 lên 384×672 rồi `predict` tensor): box mAP 0.1209 → 0.1347 (+1.4 điểm). Phần còn lại (~1.5 điểm tới 0.1494) **chưa giải thích được** (đã loại: INTER_AREA vs LINEAR — tương đương ở tỉ lệ 2×; `multi_label`/NMS — nhánh end2end không dùng; `max_det`). Hiệu ứng này làm số "ultralytics val" lạc quan hơn pipeline triển khai thật; harness đo pipeline triển khai nên là số tham chiếu cho Pilot-S.
- Lưu ý: `data_valreport.yaml` có `path: .` — ultralytics hiểu theo cwd/datasets_dir nên báo "images not found"; `crosscheck.py` sinh bản yaml tạm với đường dẫn tuyệt đối (không sửa file gốc).

### Phân rã thời gian (ms/ảnh, trung bình, conf 0.001, ~72–83 det/ảnh)
| cấu hình | decode | pre | infer | post | RLE | tổng |
|---|---|---|---|---|---|---|
| yolo26n torch | 6.0 | 2.3 | 73.5 | 26.9 | 188 | ~297 |
| yolo26n ORT | 6.1 | 3.5 | 75.5 | 62.3 | 243 | ~390 |
| yolo26n OV default | 6.1 | 3.4 | 92.6 | 35.8 | 244 | ~382 |
| yolo26n OV avx2 | 6.1 | 3.4 | 136.6 | 35.6 | 243 | ~425 |
| yolo26n torch **conf 0.25** (6.3 det/ảnh) | 6.0 | 2.0 | 70.0 | 6.9 | 11.8 | ~97 |
| rfdetr nano torch | 5.9 | 6.1 | 307 | 96 | 164 | ~579 |
| rfdetr nano ORT | 6.0 | 6.6 | 297 | 101 | 170 | ~581 |
| rfdetr nano OV default | 6.0 | 5.9 | 345 | 87 | 168 | ~613 |

**Phát hiện chính**: ở conf 0.001 (setting eval) mỗi ảnh có 70–100 det, nên bước chuyển mask → RLE (+upsample mask) chiếm 50–60 % thời gian e2e (≈190–245 ms, hơn cả forward 73 ms). Ở ngưỡng vận hành conf 0.25 yolo26n đạt **9.5 img/s e2e (94 ms)** — vượt SLA 3 img/s dễ dàng, trong khi `thr_img_s` ghi ở conf 0.001 (3.3) chỉ vừa chạm SLA. `thr_img_s` trong matrix hiện phản ánh trường hợp xấu nhất; cần quyết định setting chuẩn (xem đề xuất).

### Ảnh hưởng ISA (`ONEDNN_MAX_CPU_ISA=AVX2`, xác nhận lại ở mức pipeline đầy đủ)
| model | runtime | infer p50 default → avx2 | e2e p50 | thr |
|---|---|---|---|---|
| yolo26n | OpenVINO | 90.4 → 132.5 ms (**+47 %**) | 399 → 446 | 2.59 → 2.32 |
| yolo26n | ORT | 74.5 → 72.6 (không đổi) | 410 → 411 | 2.53 → 2.51 |
| rfdetr nano | OpenVINO | 340 → 522 ms (**+53 %**) | 618 → 816 | 1.64 → 1.23 |
Biến chỉ có tác dụng với OpenVINO (oneDNN) như T0.ISA; ORT (MLAS) bỏ qua → với ORT `isa=avx2` chưa mô phỏng được (cần knob khác; ORT vẫn nhanh hơn OV ở FP32 trên cả hai ISA). mAP không đổi theo ISA. Torch: không thử (torch dùng oneDNN nhưng biến chưa kiểm chứng cho torch trong phạm vi task).

## Sự cố & cách xử lý
1. RLE chậm (1.4 s/ảnh): mask uint8 (N,720,1280) → `astype` + `asfortranarray` copy lớn. Sửa: một lần transpose liên tục (N,W,H) rồi encode view F-order từng mask → 0.1–0.25 s. (intervened, ~10 ph)
2. RF-DETR scores lệch ~1e-3 so với `predict()`: do resize uint8 của cv2 trước nội suy; đổi sang float32 → lệch 2.6e-6.
3. `data_valreport.yaml` `path: .` không dùng được trực tiếp với `ultralytics val` (xem trên).
4. Không có lỗi export: yolo26n ONNX/OV 4 s, rfdetr nano ONNX 7 s (`results/export_matrix.csv`). RF-DETR OV đọc ONNX thẳng nên **không** thử `export(format="openvino")` (cần extras). TFLite không thử ở local (spec: Kaggle).
5. Đồng hồ hệ thống/timestamp trong task_log là ước lượng (ghi theo thứ tự thực hiện).

## Đánh giá quy trình
- Tự động tốt: eval, bench một lệnh/cấu hình (export → worker → eval → matrix), validate runner RF-DETR bằng so khớp từng det. Một bench ~4 phút (200 ảnh pass đầy đủ chiếm ~60–120 s ở conf 0.001); ma trận 20–30 cấu hình ≈ 2 giờ chạy tuần tự (không song song được vì 4 vCPU).
- Mong manh: (a) khác biệt đệm ảnh giữa `predict`, `val`, export tĩnh làm số đo lệch 1–2 điểm giữa các đường — phải ghi rõ đường nào; (b) tốc độ bị chi phối bởi RLE ở conf thấp nên so sánh runtime bị che bởi hậu xử lý; (c) lớp hiếm: AP từng lớp / two_wheel rất nhiễu (val: rider 15, train 2) — CI bootstrap cho y26n_640: mask mAP 95 % CI [0.093, 0.146], ap_two_wheel [0.003, 0.056] (rộng hơn cả khác biệt giữa các model) → mọi so sánh two_wheel trên val200 không kết luận được; (d) RSS ORT-RF-DETR 1.5 GB (arena) cao hơn OV 0.7 GB.
- Full-scale ước lượng: eval 200 ảnh ~10 s (CI 200 lần thêm ~vài giây nhờ AP nhanh trên evalImgs); bench đầy đủ 1 cấu hình ~4 ph → 60 cấu hình ≈ 4 giờ.

## Đề xuất điều chỉnh kế hoạch/quy trình
1. Tách hai số: `thr_img_s` @conf 0.001 (eval) và `thr_img_s_deploy` @ngưỡng pre-label (chọn trên tune); SLA 3 img/s phải kiểm trên số thứ hai. Cần thêm cột hoặc ghi vào notes (hiện: 1 dòng conf 0.25 trong matrix, đánh dấu "not comparable" để pareto bỏ qua).
2. Chốt "số tham chiếu mAP" là pipeline harness (predict thật, letterbox tối thiểu cho .pt/ tĩnh cho export); dùng `ultralytics val` chỉ làm sanity (dự kiến cao hơn 1–2 điểm). Sửa spec §4 (≤0.2) thành: kiểm chứng **metric** bằng cách chấm predictions.json của ultralytics (đạt 0.01–0.14 điểm), không so với số val nội bộ.
3. Giảm chi phí RLE nếu cần SLA ở conf thấp: cắt mask theo hộp, hoặc encode ở độ phân giải thấp; đo riêng trước khi quyết.
4. Xuất YOLO ONNX/OV với kích thước chữ nhật (imgsz=[384,640]) hoặc dynamic để giống `.pt` và bỏ chênh 0.07 điểm mAP + tiết kiệm ~40 % FLOP đệm.
5. Với OpenVINO ưu tiên `isa=default` (AVX-512); `isa=avx2` chỉ để mô phỏng laptop AVX2 và chỉ có nghĩa với OV — cân nhắc thêm profile "ORT, 2 thread" hoặc kiểm tra CPU thật nếu cần đại diện laptop.
6. Mở rộng val/tune bằng lấy mẫu phân tầng lớp hiếm (đã có ở GĐ1) trước khi dùng `ap_two_wheel` làm tiêu chí chấp nhận; luôn kèm CI.
7. Khi trọng số fine-tune RF-DETR về: kiểm tra lại ánh xạ nhãn (`class_map=ft`: slot i → category_id i+1, tham số `label_offset` nếu đào tạo dùng id 1..8) bằng 1 ảnh có GT trước khi chạy bench.
