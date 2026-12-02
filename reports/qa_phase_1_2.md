# QA GĐ1 + GĐ2 — Soát độc lập (Pilot-S, A7)

Ngày 2026-12-02. Phạm vi: `reports/phase_1_data.md`, `reports/phase_2_harness.md`, `kaggle/kernels/s1_pilot_data/build.py`, `src/{eval,infer,bench,report}`, `tests/`, `results/{matrix.csv,task_log.csv,env_local.md,crosscheck_eval.json}`, `results/bench/*`, `runs/s1/s1_report.json`. Không sửa code. Chỉ chạy các kiểm tra nhẹ: pytest, pycocotools trên prediction có sẵn, và predict hộp (box-only) trên 200 ảnh val (khoảng 50 s mỗi lần). Script kiểm tra nằm ở scratchpad của phiên QA, không thuộc repo.

## Kết luận

| Giai đoạn | Kết luận | Lý do chính |
|---|---|---|
| GĐ1 Dữ liệu | **Đạt, có vấn đề** | Các split rời nhau theo tên và theo md5 nội dung. calib ⊂ train. Val không được dùng để train hay chọn checkpoint. Chuyển đổi RLE trung thực. Vấn đề: val bị **một chuỗi video chiếm tỉ trọng lớn** (F4). Có chuỗi video dùng chung giữa train/tune và giữa val/pilot. trailer/caravan bị xoá thay vì đánh dấu ignore. |
| GĐ2 Harness | **Đạt, có vấn đề** | Phần metric đúng: tests 3/3 pass, eval của ta trên `predictions.json` của ultralytics lệch 0.01 điểm (mask), CI tái lập được. Vấn đề: (a) khoảng chênh "chưa giải thích" ~1.5 điểm đã tìm ra nguyên nhân, và kết luận "đã loại multi_label" trong báo cáo là sai (F1); (b) so sánh tốc độ giữa các runtime bị lệch do khác kích thước đầu vào (F2); (c) có bug tiềm ẩn về cache export và ánh xạ lớp (F3). **Phải sửa F2 và F3 trước khi chạy bench GĐ4.** |

## Đã kiểm chứng là đúng
- Split: không trùng tên giữa train/tune/val/pilot/unlabeled. calib (100) ⊂ train. Không có ảnh trùng nội dung (md5) giữa các split. COCO json, `images/`, `yolo/images/` và layout rfdetr đều khớp `configs/splits/*.txt`. 100% ảnh 1280×720.
- Val không rò rỉ vào train: `train_yolo.py` dùng `data.yaml` (val=tune) để train và chọn `best.pt`, còn `data_valreport.yaml` chỉ dùng để báo cáo. `result.json` mask 0.12114 khớp crosscheck CPU đến 1e-8.
- Eval: category id 1..8 khớp spec. Ánh xạ COCO80→BDD và COCO91→BDD đúng. RLE: round-trip `masks_to_rle` (ndarray và torch, mask ở mép ảnh) cho kết quả khớp tuyệt đối, size [720,1280]. Diện tích S/M/L dùng `area` từ mask ở độ phân giải gốc. max_det 100 theo ảnh. `_fast_ap` khớp COCOeval (test). Tái lập CI của y26n_640: mask [0.0927, 0.1461], two_wheel [0.0025, 0.0559], khớp báo cáo.
- Bench: worker chạy trong subprocess riêng, `ONEDNN_MAX_CPU_ISA` được đặt trước khi import. Warm-up 20 ảnh khác với 100 ảnh đo. Eval chạy ở process cha. Các số trong bảng GĐ2 truy được về `results/bench/*_worker.json` và `*_detail.json`.

## Phát hiện (xếp theo mức độ)

### F1 — CAO — Đã tìm ra nguyên nhân khoảng chênh `model.val` và predict; báo cáo GĐ2 loại nhầm multi_label
- **Bằng chứng.** Ultralytics 8.4.225 mặc định `nms=None`, tức "NMS ngoài". Cả `yolo26n-seg.pt` lẫn `y26n_640/best.pt` đều có `head.end2end=False`. Input vào NMS có shape `(1,44,5040)`, nghĩa là đầu one-to-many cộng NMS, **không** phải nhánh end2end. Trong trường hợp này `val` gọi NMS với `multi_label=True`, còn `predict` dùng `multi_label=False`. Ví dụ ảnh `7e5ef657…`: val cho 100 det, gồm các hộp trùng nhau mang lớp khác nhau; predict chỉ cho 64–69 det.
- **Thí nghiệm** (box mAP, 200 ảnh val, y26n_640):

| cấu hình | box mAP |
|---|---|
| predict 384×640, không retina | 0.1209 |
| harness (retina; ít det bị lọc vì mask rỗng hơn) | 0.1243 |
| predict 384×640 + `multi_label=True` | 0.1351 (+1.4) |
| đệm kiểu val 384×672 (tensor giống hệt val, maxdiff 0.0) | 0.1347 |
| 384×672 + `multi_label=True` | **0.1470** |
| ultralytics val `predictions.json` | 0.1494 |

  Phần dư còn lại khoảng 0.24, nhiều khả năng do bộ lọc `keep = mask không rỗng` của predictor (val không lọc det có mask rỗng). Thí nghiệm này chạy không retina nên khoảng 870 det bị loại. Khoảng chênh tập trung ở các lớp ít GT: motorcycle 0.044 so với 0.134, bus, truck, rider. Car và pedestrian gần như bằng nhau.
- **Tác động.** Số của harness (single-label) vẫn là số đúng để đánh giá triển khai, vì multi-label sinh hộp trùng khác lớp, không hợp với pre-label. Tuy nhiên câu "đã loại multi_label/NMS — nhánh end2end không dùng" trong báo cáo GĐ2 là sai. Hệ quả rộng hơn: **YOLO26 hiện đang được đo ở chế độ NMS chứ không phải NMS-free**, nên latency đã gồm NMS. Với `nms=False` (head one2one), box mAP là 0.1286, so với 0.1209 của đường NMS single-label không retina.
- **Sửa (harness).** Thêm tham số `--nms-mode {nms,e2e}` và cột `nms_mode` vào matrix. Chốt một chế độ cho YOLO26, đề xuất e2e vì đây là thiết kế gốc của YOLO26, và dùng cùng chế độ đó cho export ONNX/OV. Sửa đoạn crosscheck trong báo cáo GĐ2 theo bảng trên. Ghi rõ phiên bản ultralytics là một phần của "hợp đồng suy luận" (inference contract).

### F2 — CAO — So sánh tốc độ và mAP giữa runtime YOLO bị lệch do khác kích thước đầu vào
- **Bằng chứng.** `.pt` chạy letterbox chữ nhật 384×640. ONNX/OV export tĩnh 640×640 (input `[1,3,640,640]`). Với ORT, `lat_infer` là 74.5 ms trên 409.6k pixel, còn torch là 72.5 ms trên 245.8k pixel, nên tính trên mỗi pixel thì ORT nhanh hơn khoảng 1.6 lần. Ngược lại, e2e của ORT chậm hơn (410 so với 312 ms) vì post 62 so với 27 ms và RLE 243 so với 188 ms, dù cùng 71.5 det/ảnh. Báo cáo chỉ nêu ảnh hưởng tới mAP (−0.07), không nêu ảnh hưởng tới latency.
- **Tác động.** Mọi kết luận kiểu "runtime X nhanh hơn Y" từ matrix hiện tại đều chưa hợp lệ. Pareto của GĐ4 sẽ sai nếu giữ nguyên.
- **Sửa (harness).** Export với `imgsz=(384,640)`, tĩnh hoặc dynamic, hoặc đưa cùng một tensor đã letterbox vào mọi runtime. Thêm cột `input_hw`. Đo lại 6 dòng YOLO.

### F3 — CAO (bug tiềm ẩn, chưa gây lỗi số hiện tại) — Định danh artifact và ánh xạ lớp dựa vào tên file hoặc đường dẫn
- **Bằng chứng.**
  - `export_yolo` cache theo `{pt.stem}_{imgsz}_{precision}` và trả về luôn nếu thư mục đã có. Mọi checkpoint fine-tune đều tên `best.pt` (y26n_640, y26n_960, y11n_640, y26m), nên tất cả sẽ dùng chung `runs/export/best_640_fp32`: ORT/OV sẽ **âm thầm đo nhầm model**.
  - `export_rfdetr` cache theo stem, cùng rủi ro.
  - `class_map` mặc định là `"coco"` nếu đường dẫn có thư mục `weights`. Bố cục chuẩn của ultralytics là `…/weights/best.pt` (chính docstring của `crosscheck.py` dùng đường này), nên checkpoint fine-tune sẽ bị ánh xạ COCO80→BDD: lớp 1 (rider) thành bicycle, 3 (truck) thành motorcycle, 4 (bus) bị bỏ, v.v.
  - `tag` mặc định là stem, tức `"best"`.
- **Sửa (harness).** Key cache = sha1 nội dung (8 ký tự) + tag. Bắt buộc truyền `--tag` và `--class-map`, báo lỗi nếu thiếu. Thêm sanity check: chạy 1 ảnh có GT, mAP50 của lớp car phải lớn hơn 0.

### F4 — CAO (với diễn giải số) — Val bị một chuỗi video chiếm tỉ trọng lớn; các split có chuỗi video dùng chung
- **Bằng chứng.** Tên ảnh BDD có dạng `<video>-<frame>`.
  - Val: **37/200 ảnh (18.5%) và 696/2736 instance (25%)** đến từ một chuỗi `a91b7555`, trong đó có 5/15 rider, 3/9 motorcycle và 431 vật nhỏ. Pilot có 9/50 ảnh từ chuỗi này.
  - Chuỗi dùng chung giữa train và tune: 3 chuỗi (`00e9be89`: 14 ảnh train, 2 ảnh tune). Giữa val và pilot: 3 chuỗi.
  - Mask mAP của y26n_640 khi bỏ chuỗi này là 0.1029, so với 0.1076 khi giữ. CI bootstrap theo cụm (video) là [0.0909, 0.1304], CI theo ảnh là [0.0927, 0.1461].
- **Tác động.** Val kém đại diện. Bootstrap theo ảnh giả định các ảnh độc lập, điều này sai với các frame liên tiếp. Tune (dùng chọn `best.pt` và ngưỡng conf) hơi lạc quan.
- **Sửa (data).** Ở full-scale: chia split theo nhóm video và giới hạn tối đa khoảng 2 frame mỗi chuỗi. Với Pilot-S: giữ val đóng băng, nhưng (harness) thêm bootstrap theo cụm prefix và chỉ số độ nhạy "không có a91b7555".

### F5 — TRUNG BÌNH — mAP trung bình 8 lớp bị các lớp quá ít GT chi phối; so sánh model chưa có bootstrap ghép cặp
- **Bằng chứng.** Val có train 2 GT, motorcycle 9, rider 15. Lợi thế của RF-DETR so với yolo26n (2.24 điểm) có 0.74 điểm đến từ AP lớp train (0.059/8). Khoảng chênh val/predict ở F1 cũng nằm gần hết ở các lớp hiếm.
- **Sửa (harness).** Báo thêm `mask_map_7c` (bỏ lớp train) làm chỉ số chính, đúng với plan §10.1. Thêm bootstrap ghép cặp (cùng mẫu resample cho hai model) cho mọi phép so sánh. Ví dụ ở F6.

### F6 — TRUNG BÌNH — y26n_640 fine-tune (0.1076) thấp hơn zero-shot (0.1245): khả năng cao là thật do train quá ít, không phải lỗi eval
- **Bằng chứng.**
  - Cùng một pipeline cho cả hai. Ultralytics val của bản fine-tune cũng chỉ 0.1211.
  - Ánh xạ lớp đúng: AP car tăng 0.298→0.317. Các lớp còn lại giảm: truck −0.052, bus −0.028, motorcycle −0.034, bicycle −0.031.
  - Bootstrap ghép cặp, chênh mask mAP: −1.7 điểm, CI95 [−3.5, +0.2] (7 lớp: [−4.0, +0.3]). Vậy "không cải thiện" là chắc chắn, còn "kém hơn" chỉ ở mức biên.
  - Nguyên nhân hợp lý theo `runs/train/y26n_640/{args.yaml,results.csv}`:
    1. Chỉ khoảng **480 iteration** (500 ảnh / batch 16 × 15 epoch).
    2. `optimizer=auto` chọn AdamW lr≈8.3e-4 (`lr/pg0` đỉnh 7.2e-4), không phải SGD 0.01.
    3. Head phân lớp khởi tạo lại 80→8 lớp, mất tri thức COCO cho truck/bus/motorcycle trong khi train chỉ có 78–298 instance mỗi lớp.
    4. Loss train vẫn đang giảm (cls 2.41→1.32): chưa hội tụ.
    5. `best.pt` (epoch 11) chọn trên tune quá thưa (rider 3, motorcycle 2, train 0). Precision(B) dao động 0.30–0.71, tức nhiễu lớn.
    6. close_mosaic=10 nên mosaic chỉ chạy 5 epoch.
- **Tác động.** Ở cấu hình Pilot-S, xếp hạng student và tín hiệu KD phản ánh *tốc độ thích nghi*, chưa phản ánh năng lực model.
- **Sửa (training).**
  - Đặt ngân sách theo số iteration (≥3–5k), chỉ định optimizer và lr rõ ràng.
  - Khởi tạo head 8 lớp từ các hàng tương ứng của head COCO (person→pedestrian/rider, bicycle, car, motorcycle, bus, train, truck), hoặc freeze backbone vài epoch đầu.
  - Dùng tune lớn hơn hoặc phân tầng để chọn checkpoint.
  - Lấy zero-shot làm sàn bắt buộc ở G1.

### F7 — TRUNG BÌNH — `thr_img_s` @conf 0.001 không phải số triển khai; mục "RLE" gộp cả bước dựng mask
- **Bằng chứng.**
  - `r.masks.data` ở chế độ retina được dựng *lười* (lazy) khi truy cập và bị tính vào mục `rle`. Đo trên 10 ảnh: dựng mask 21–43 ms, RLE 52–160 ms, tức khoảng 1.5 ms cho mỗi mask full-frame.
  - Ở conf 0.25: 9.5 img/s, nhưng spread **8.6%**, vượt ngưỡng 5% mà báo cáo không ghi nhận (báo cáo viết "0.6–4.9 %").
  - `thr` không tính thời gian ghi JSON. Spec yêu cầu có tính, nhưng ảnh hưởng dưới 1%.
- **Sửa (harness).**
  - Thêm cột `thr_deploy` (conf chọn trên tune).
  - Tách timing `mask` và `rle`.
  - Encode RLE trong phạm vi hộp.
  - Cờ cảnh báo khi spread > 5%.

### F8 — TRUNG BÌNH — Số thread không được cố định cho YOLO ORT/OV; mô phỏng AVX2 chỉ có nghĩa với OV
- **Bằng chứng.**
  - Bench đặt `ORT_INTRA_OP_NUM_THREADS`. ORT không đọc biến này; chỉ có ultralytics đọc, và khi thấy biến thì ultralytics *bỏ* bước tự đặt `intra_op_num_threads`. OV qua AutoBackend dùng toàn bộ core.
  - Trên VM 4 vCPU (4 socket × 1 core) nên vô tình vẫn là 4 thread. Trên laptop (T2.5/E5) sẽ dùng mọi core.
  - Dòng torch không có knob ISA (cần `ATEN_CPU_CAPABILITY=avx2` cùng với `ONEDNN_MAX_CPU_ISA`). ORT không mô phỏng được.
  - Xeon 8171M không có VNNI, nên tốc độ INT8 ở GĐ6 sẽ bị đánh giá thấp so với laptop có AVX-VNNI.
- **Sửa (harness).** Đặt thread tường minh: `SessionOptions`, `INFERENCE_NUM_THREADS`, hoặc `taskset`. Ghi số thread thực tế vào notes. Gắn nhãn `isa=avx2` là "proxy chỉ cho OV". Số cuối cùng phải đo trên máy thật.

### F9 — THẤP — trailer/caravan bị xoá thay vì đánh dấu ignore
- **Bằng chứng.** Val200 có 12 instance như vậy. Model đoán truck hoặc car trên các vùng này sẽ bị tính là FP. Việc bỏ mask diện tích 0 là đúng, vì không thể khớp. Với 6 instance suy biến, chỉ YOLO label bỏ chúng, COCO GT vẫn giữ: cũng đúng.
- **Sửa (data).** Thêm các vùng này vào COCO GT với `iscrowd=1`, category gần nhất (trailer→truck, caravan→car), để COCOeval bỏ qua det trùng vùng. Ảnh hưởng ước tính dưới 0.1 điểm, nhưng nên làm đúng từ full-scale.

### F10 — THẤP — Vấn đề quy trình và truy vết
- **Bằng chứng.**
  - `task_log.csv` có `end_utc` 10:30 và 11:00, trong khi thời điểm QA đang chạy là 10:04–10:15 UTC và file kết quả cuối cùng sửa lúc 10:00. Vậy timestamp là bịa hoặc ước lượng, và `wall_min` không dùng được để ngoại suy chi phí, vốn là đầu ra chính của Pilot-S.
  - `reports/phase_1_data.md` dòng 14 ghi username Kaggle thật. Spec yêu cầu thay bằng `<user>`.
  - Matrix thiếu các cột conf, iou, nms_mode, input_hw, retina, class_set. Pareto trộn zero-shot với fine-tune và vẽ cả dòng lặp lại.
  - Mask mAP 0.1211 do ultralytics tính nội bộ dùng GT là polygon YOLO (lossy). Đây là một phần lý do vì sao nó khác 0.1244 khi bật `save_json`.
- **Sửa.**
  - Orchestrator/A8: ghi task log bằng wrapper tự lấy giờ hệ thống.
  - Data agent: thay username trong báo cáo.
  - Harness: bổ sung các cột còn thiếu.

## Bài học quy trình cho plan v2
1. **Hợp đồng suy luận (inference contract) cho mỗi dòng matrix**: phiên bản thư viện, input_hw và kiểu letterbox, conf, iou, nms_mode (multi_label hay e2e), max_det, retina, class_set, số thread thực tế, isa. Chỉ so sánh các dòng có cùng hợp đồng.
2. **Kiểm chứng eval gồm hai bước**: (a) cùng prediction thì hai bộ metric phải khớp (đã làm, ≤0.15); (b) phân rã khoảng chênh val/predict theo checklist cố định: padding, multi_label, lọc mask rỗng, retina, polygon GT. Không dùng ngưỡng ≤0.2 so với số val nội bộ.
3. **Ghim phiên bản ultralytics và kiểm tra hành vi**: ví dụ `nms=None` khiến YOLO26 không còn chạy NMS-free. Có test tự động in ra `head.end2end` và shape output.
4. **Định danh artifact bằng hash nội dung**. Không suy đoán ánh xạ lớp từ đường dẫn. Kiểm tra 1 ảnh có GT trước mỗi bench.
5. **Split theo nhóm video**, bootstrap theo cụm, bootstrap ghép cặp khi so sánh model, chỉ số chính là 7 lớp.
6. **Ngân sách train tính theo iteration**. Baseline zero-shot là sàn bắt buộc ở G1.
7. **Task log ghi tự động**. Cảnh báo tự động khi spread > 5%.
8. **QA nên chạy ngay sau khi có 1–2 dòng bench**, trước khi ma trận phình to. F2 và F3 phát hiện sớm thì rẻ hơn.

## Phân công sửa
| ID | Ai sửa | Khi nào |
|---|---|---|
| F2, F3 | Harness (A3) | Trước bench GĐ4 |
| F1, F5, F7, F8 | Harness (A3) | Trước GĐ4 (F1 và F5 chỉ cần cột và báo cáo) |
| F6 | Training (A4) | Plan v2 hoặc full-scale |
| F4, F9 | Data (A2) | Full-scale; Pilot-S chỉ cần thêm CI theo cụm |
| F10 | Orchestrator, A8, A2 | Ngay |
