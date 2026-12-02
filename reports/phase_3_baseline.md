# GĐ3 — Baseline (Pilot-S)

## Mục tiêu
Huấn luyện 3 student Ultralytics (`yolo26n-seg` @640, `yolo11n-seg` @640, `yolo26n-seg` @960), 1 teacher cùng họ (`yolo26m-seg` @640, 30 ep), và 2 mô hình RF-DETR-Seg (Nano 15 ep, Medium 30 ep làm teacher khác họ) trên Kaggle 2×T4; đo mAP trên val200 (đóng băng). Pilot-S đánh giá quy trình, không tìm model tốt nhất (500 ảnh train, 15–30 epoch → mô hình chưa hội tụ).

## Đã làm
| task_id | mô tả | trạng thái | thời gian | GPU-phút |
|---|---|---|---|---|
| T3.1 | Train teacher `y26m_640_teacher` 30 ep (kernel `s3-train-yolo`, GPU0) | auto | 16.5 phút train | 16.5 |
| T3.2 | Eval val200 (`model.val(data_valreport.yaml, conf=0.001, max_det=100)`) cho cả 4 model Ultralytics + eval test(=val200) của RF-DETR | auto | trong kernel | 0 thêm |
| T3.3 | Student `y26n_640` / `y11n_640` / `y26n_960` 15 ep (GPU1 chạy tuần tự) | auto | 4.3 / 3.0 / 6.4 phút | 13.7 |
| T3.RFDETR | RF-DETR-Seg Nano (15 ep) + Medium (30 ep), kernel `s3-rfdetr-b` | intervened (kernel kẹt hàng đợi) | 17.3 / 46.9 phút train | 48.9 (kernel wall; hai tiến trình song song) |

Tổng GPU kernel-wall GĐ3: 16.9 (Ultralytics) + 48.9 (RF-DETR) = **65.8 phút**. T3.0 (train có resume) chưa làm (không cần trong Pilot-S; kernel ngắn).
Cấu hình: Ultralytics 8.4.225 mặc định, `seed=42`, **batch=16**, workers 2, `data.yaml` (val=tune, 100 ảnh) trong lúc train, best.pt theo fitness của ultralytics; torch 2.11+cu130 trên Kaggle. RF-DETR 1.12.1: `train(dataset_dir=rfdetr/, epochs, batch_size=8, grad_accum_steps=1, seed=42, run_test=True)`, còn lại mặc định (lr 1e-4, EMA, multi-scale); best = `checkpoint_best_total.pth`; valid=tune, test=val200.

**Độ phân giải gốc RF-DETR (phiên bản 1.12.1)**: Nano = **312×312** (patch 12, 100 query), Medium = **432×432** (patch 12, 2 cửa sổ, 200 query) — ảnh 1280×720 bị resize vuông. YOLO huấn luyện letterbox 640/960 theo cạnh dài.

## Kết quả số
Nguồn: `results/train_summary.csv`, `runs/train/<tag>/result.json`, `results/train_per_class_ap.json`. Tập đánh giá val200 (2736 instance). Số RF-DETR do chính `rfdetr` báo (pycocotools/vernier, `eval_max_dets=500`, trọng số best), số YOLO do `ultralytics val` (max_det 100) — **hai nguồn không cùng bộ eval**, nên so sánh chéo họ chỉ mang tính tham khảo (harness `src/eval` của GĐ2 sẽ là số chính thức; riêng `y26n_640` harness cho 0.108 vs ultralytics 0.121, xem `results/crosscheck_eval.json`).

| tag | imgsz | ep | train_min | mask mAP50-95 | mask mAP50 | box mAP50-95 | nguồn |
|---|---|---|---|---|---|---|---|
| y26n_640 | 640 | 15 | 4.33 | 0.1211 | 0.2141 | 0.1480 | ultralytics_val |
| y11n_640 | 640 | 15 | 3.04 | 0.1118 | 0.1920 | 0.1337 | ultralytics_val |
| y26n_960 | 960 | 15 | 6.35 | **0.1661** | 0.2794 | 0.1872 | ultralytics_val |
| y26m_640_teacher | 640 | 30 | 16.50 | 0.1291 | 0.2377 | 0.1731 | ultralytics_val |
| rfdetr_seg_n | 312 | 15 | 17.25 | 0.1586 | 0.2863 | 0.1980 | rfdetr_eval |
| rfdetr_seg_m_teacher | 432 | 30 | 46.91 | **0.1936** | 0.3297 | 0.2339 | rfdetr_eval |

AP từng lớp (mask cho YOLO; **RF-DETR chỉ cho AP box từng lớp** — không có AP mask từng lớp, ghi trong `results/train_per_class_ap.json`). Lớp hiếm trong val200: rider 15, motorcycle 9, bicycle 27, train 2 instance (nhỏ → nhiễu rất lớn, đừng diễn giải `train`; mAP Ultralytics là trung bình 8 lớp nên lớp `train` AP≈0 kéo mAP xuống).

| tag | ped | rider (15) | car | truck | bus | train (2) | moto (9) | bike (27) | two_wheel |
|---|---|---|---|---|---|---|---|---|---|
| y26n_640 (mask) | .197 | .011 | .282 | .136 | .227 | 0 | .105 | .011 | .042 |
| y11n_640 (mask) | .178 | .008 | .278 | .161 | .216 | .027 | .010 | .016 | .011 |
| y26n_960 (mask) | .262 | .058 | .342 | .250 | .236 | 0 | .093 | .088 | .080 |
| y26m_teacher (mask) | .221 | .074 | .302 | .221 | .191 | 0 | .002 | .021 | .032 |
| rfdetr_n (box AP) | .226 | .106 | .376 | .319 | .282 | .081 | .127 | .068 | .100 (box) |
| rfdetr_m (box AP) | .310 | .141 | .440 | .349 | .315 | .035 | .204 | .077 | .141 (box) |

**Thông tin cho cổng (teacher vs student, val200)**: `yolo26m` (0.129) chỉ hơn `y26n_640` cùng độ phân giải 0.008 mask mAP (nằm trong nhiễu) và **thua** `y26n_960` (0.166); sau 30 epoch/500 ảnh teacher YOLO chưa phải teacher tốt. RF-DETR-M (0.194) hơn RF-DETR-N 0.035 và hơn mọi student YOLO ở 640 (+0.07 so với y26n_640; khác bộ eval, xem trên). Student YOLO @960 vượt @640 +0.045 → "train lại đúng độ phân giải" có tác dụng lớn (nhưng chi phí train ×1.5). Tất cả đều ≪ ngưỡng SLA thực tế vì mô hình chưa hội tụ.

## Sự cố & cách xử lý
1. **Kernel RF-DETR kẹt `QUEUED` >80 phút** (08:51–10:10Z) dù kernel YOLO đã xong sau 17 phút; push lại v2 báo `Maximum batch GPU session count of 2 reached` khi thử đẩy kernel khác → có phiên cũ chết giữ chỗ. Xử lý: `kaggle kernels delete` rồi push dưới slug mới `s3-rfdetr-b` → chạy ngay. Mất ~80 phút thời gian chờ, 0 GPU-phút. (1 lần can thiệp, không tính vào luật 2 lần thất bại vì khác bước/nguyên nhân hạ tầng.)
2. RF-DETR `rfdetr.__version__` không tồn tại (ghi `?`); phiên bản lấy từ pip pin 1.12.1 (`rfdetr[train,loggers]` cần extras để train).
3. Định dạng COCO RF-DETR (category id 1..8) chạy thẳng, không cần sửa; `class_names` đọc đúng.
4. Ultralytics cache nhãn ghi vào thư mục dữ liệu giải nén ở `/kaggle/temp` — OK, tar giải nén chỉ ~10 s.
5. Chưa đo chênh lệch số seed (1 seed) — mọi delta < ~0.01 mask mAP nên coi là nhiễu.

## Đánh giá quy trình
- Tự động tốt: pip pin → giải nén tar → 2 tiến trình/2 GPU → eval val200 → json; cả 4 model YOLO xong trong 17 phút kernel không lỗi. Chuỗi RF-DETR cũng tự động (train + `evaluate(split='test')` trả mask & box mAP).
- Mong manh: hàng đợi Kaggle GPU (không kiểm soát được), checkpoint RF-DETR cần `trust_checkpoint=True`, hai bộ eval khác nhau (max_dets 100 vs 500, độ phân giải), AP mask từng lớp của RF-DETR không có sẵn.
- Ước lượng full-scale: dữ liệu ×~10–20 (5–10k ảnh) và 100+ epoch ⇒ YOLO26m @640 ≈ 16.5 × 20 × 3 ≈ 15 GPU-giờ, RF-DETR-M ≈ 47 × 20 × 3 ≈ 45 GPU-giờ; vượt quota tuần 30 h ⇒ phải có train có resume (T3.0) và cắt theo phiên 9 h.

## Đề xuất điều chỉnh kế hoạch/quy trình
1. Báo mọi mAP chính thức từ `src/eval` (cùng predictions JSON, max_det 100) cho cả RF-DETR: thêm bước export dự đoán của RF-DETR (bỏ phụ thuộc số tự báo).
2. Teacher YOLO cần train dài hơn / đa dạng hơn trước khi dùng làm teacher; ở Pilot không nên chốt "teacher cùng họ vô dụng" chỉ từ 30 epoch × 500 ảnh. Cân nhắc @960 cho teacher.
3. Luôn chạy ≥2 seed hoặc bootstrap CI cho delta student (delta ±0.01 không phân biệt được).
4. Thêm cơ chế phát hiện kernel kẹt hàng đợi: timeout 15 phút `QUEUED` → xoá + push lại slug mới (đã chứng minh hiệu quả).
5. Đặt `log_per_class_metrics` và lưu predictions để tính AP mask từng lớp / `ap_two_wheel` cho RF-DETR.
6. Lớp `train` (2 instance val) nên bị loại khỏi mAP trung bình trong báo cáo Pilot, hoặc val phải lấy mẫu phân tầng (như đề xuất GĐ1).
