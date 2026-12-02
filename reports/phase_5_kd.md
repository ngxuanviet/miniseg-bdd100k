# GĐ5 — Nhãn giả & KD ngắn (Pilot-S)

## Mục tiêu
Dùng 2 teacher (`y26m_640_teacher`, `rfdetr_seg_m_teacher`) tạo nhãn giả cho 1000 ảnh unlabeled với ngưỡng chọn theo precision ≥ 0.90 trên `tune`(100), rồi train ngắn student `yolo26n-seg` @640 15 ep trên train500 + pseudo1000 và so với baseline `y26n_640` trên val200. Kèm đánh giá khả thi KD đặc trưng/logit (không GPU).

## Đã làm
| task_id | mô tả | trạng thái | thời gian | GPU-phút |
|---|---|---|---|---|
| T5.1a | Dự đoán tune+unlabeled bằng y26m (2.0 phút), match mask IoU≥0.5, chọn ngưỡng, ghi nhãn giả YOLO-seg (kernel `s5-kd`) | auto | 11 phút kernel | 10.7 (gồm KD) |
| T5.1b | Tương tự với RF-DETR-M (6.1 phút dự đoán; kernel `s5-kd-rf`) | auto | 15 phút kernel | 14.8 (gồm KD) |
| T5.2 | KD ngắn: `y26n_640_kd_y26m`, `y26n_640_kd_rfdetr` (15 ep, 1500 ảnh, 7.7 phút train mỗi run) + eval val200 | auto | trong kernel | gồm ở trên |
| T5.3 | Khả thi KD feature/logit (đọc code ultralytics 8.4.225) | auto | ~15 phút | 0 |

Hai kernel tách theo từng teacher vì kernel RF-DETR bị kẹt hàng đợi (xem GĐ3); chạy chuỗi YOLO trước để sớm kiểm thử pipeline. Tổng GPU GĐ5 = 25.5 phút kernel; tổng cả hai GĐ = 91.3 phút (~1.5 giờ ≤ 5 giờ).
Mã: `kaggle/kernels/s5_kd/kd.py`, `s5_kd_rf/kd.py`. Cấu hình KD = đúng baseline (mặc định, seed 42, batch 16, `yolo26n-seg.pt`), `train: [images/train, images/pseudo]`, ảnh pseudo không có đối tượng được giữ làm ảnh nền (34 và 30 ảnh).

## Kết quả số
Nguồn: `runs/train/<tag>/result.json` (có sweep ngưỡng, bin ECE), `results/train_summary.csv`.

**Chọn ngưỡng trên tune** (1247 GT; ngưỡng thấp nhất toàn cục có precision ≥ 0.90, quét 0.05–0.95 bước 0.01; điều kiện n_pred ≥ 20):

| teacher | ngưỡng | precision@ngưỡng | recall@ngưỡng | đạt 0.90? | ECE (10 bin, score≥0.05) | số dự đoán ≥0.05 trên tune |
|---|---|---|---|---|---|---|
| y26m | 0.53 | 0.901 (555/616) | 0.445 | có | 0.079 | 2393 |
| RF-DETR-M | 0.53 | 0.900 (596/662) | 0.478 | có | 0.113 | 8904 |

Sát biên 0.90 nên ngưỡng nhạy với nhiễu (tune chỉ 100 ảnh; lớp hiếm 3/0/2/11 GT). ECE: cả hai teacher **tự tin thấp ở điểm cao–giữa** (score 0.55–0.75 nhưng đúng 0.70–0.97) — cần calibration; RF-DETR cho nhiều dự đoán điểm thấp (2549 dự đoán ở bin 0–0.1, độ đúng ≈0) nên ECE phụ thuộc sàn 0.05.

**Nhãn giả trên 1000 ảnh** (ngưỡng 0.53 cả hai):

| teacher | tổng instance | trung bình/ảnh | ảnh rỗng | ped | rider | car | truck | bus | train | moto | bike |
|---|---|---|---|---|---|---|---|---|---|---|---|
| y26m | 6190 | 6.19 | 34 | 491 | 16 | 5262 | 252 | 138 | 0 | 14 | 17 |
| RF-DETR-M | 6776 | 6.78 | 30 | 443 | 33 | 5850 | 307 | 90 | 2 | 25 | 26 |

(So sánh train500 thật: 6677 instance, 13.4/ảnh, rider 88, moto 78, bike 111 — nhãn giả thiếu mạnh lớp hiếm/nhỏ: recall thấp 0.45–0.48, nhất là ped 0.24–0.32.) Lưu ý: RF-DETR trả thêm `class_id=8` (ngoài 0–7, ~0.05% dự đoán) mà mã dự phòng của tôi ánh xạ nhầm sang `bicycle`; ảnh hưởng ≤ vài instance nhưng là lỗi cần sửa.

**KD vs baseline (val200, ultralytics_val, một seed)**:

| tag | mask mAP | Δ mask mAP vs y26n_640 | mask mAP50 | box mAP | two_wheel mask AP (rider,moto,bike) | Δ two_wheel |
|---|---|---|---|---|---|---|
| y26n_640 (baseline) | 0.1211 | — | 0.2141 | 0.1480 | 0.0422 | — |
| y26n_640_kd_y26m | 0.1148 | **−0.0063** | 0.1979 | 0.1357 | 0.0168 | −0.0254 |
| y26n_640_kd_rfdetr | 0.1366 | **+0.0155** | 0.2425 | 0.1701 | 0.0472 | +0.0050 |

Per-class mask AP KD_rfdetr: ped .197 car .284 truck .187 bus .225 rider .034 moto .077 bike .030 (train .059 trên 2 instance — vô nghĩa). Lớp hiếm có 9–27 instance val nên Δ từng lớp và Δ two_wheel nằm trong nhiễu; chỉ Δ tổng thể mới đáng nhìn, và với 1 seed, ±0.01 vẫn là nhiễu. Kết luận Pilot: nhãn giả từ teacher khác họ mạnh hơn (RF-DETR-M, 0.194 theo eval riêng) cho +0.0155 (≈ +1.5 điểm, vượt ngưỡng G3 +0.5 mAP nhưng chưa có CI); nhãn giả từ y26m (teacher yếu 0.129) làm giảm nhẹ. Hướng ưu tiên: teacher khác họ (T5.3 theo plan: chọn teacher theo mức tăng student → RF-DETR-M).

## Khả thi KD feature/logit cho YOLO26-seg (T5.3, không GPU)
Đọc `ultralytics/engine/trainer.py`, `nn/tasks.py`, `nn/modules/head.py`, `utils/loss.py` (8.4.225):
- Vòng train gọi `unwrap_model(self.model).loss(batch, preds)` (trainer.py ~557); `SegmentationModel.init_criterion` → `E2ELoss(v8SegmentationLoss)` (loss.py 1324): tổng của nhánh one2many (trọng số giảm 0.8→0.1) và one2one; `preds` là dict có `feats` (đầu vào các head sau neck), `boxes`, `scores`, `mask_coefficient`, `proto`. **Điểm chèn tự nhiên**: ghi đè `SegmentationTrainer.get_model` trả về model con có `loss()` cộng thêm số hạng KD (đã có `preds["feats"]`), và nạp teacher đóng băng trong `_setup_train`/callback `on_train_start`.
- **KD đặc trưng (feature, YOLO26m→YOLO26n)**: khả thi, ước lượng **0.5–1 ngày** (kể cả kiểm thử): lấy `feats` P3–P5 của teacher (forward song song, cùng augment/batch), thêm 1×1 conv điều hợp kênh (n/m khác số kênh) + MSE/cosine; cần đăng ký adapter trong optimizer (trainer tạo optimizer từ `model` — phải thêm tham số adapter), xử lý EMA/AMP/DDP, và `deepcopy`/lưu checkpoint sạch (loại teacher/adapter khỏi `last.pt`). Rủi ro: mosaic augment tạo batch mới mỗi bước → teacher phải chạy online (tốn ×~1.6 thời gian).
- **KD logit (YOLO26m→YOLO26n)**: khả thi, ~1 ngày: cùng cấu trúc đầu ra ⇒ KL/BCE mềm giữa `scores` (nhánh one2one và one2many) + L1/DFL trên `boxes`; khó ở chỗ chọn anchor nào chưng cất (assigner TAL của student khác teacher; dùng mask foreground của student, hoặc toàn bộ top-k) và phương án cho `mask_coefficient`/`proto` (chưng cất proto 4× nhỏ hơn bằng MSE sau nội suy). Có đường dẫn "end2end" làm one2one NMS-free: logit gần one-hot, ít thông tin "dark knowledge".
- **DETR → YOLO logit KD không trực tiếp**: RF-DETR cho tập 100–200 query ghép bipartite (không có lưới anchor), logit theo query không tương ứng vị trí/anchor của YOLO; số lớp 8 khớp nhưng không có "cùng không gian dự đoán" → phải chuyển thành nhãn mềm theo ảnh (pseudo-label có xác suất) hoặc ghép Hungarian giữa query teacher và GT/dự đoán student (tự viết loss, ≥ 2–3 ngày, nhiều rủi ro). Feature KD cross-family cần adapter học + căn không gian (ViT patch 12 ở 312/432 vs stride 8/16/32), cũng ≥ vài ngày và lợi ích chưa rõ. Do đó đường nhãn giả (đã chạy, +1.5 điểm) là lựa chọn rẻ nhất cho teacher khác họ.

## Sự cố & cách xử lý
- Kernel RF-DETR GĐ3 kẹt hàng đợi → chạy hai chuỗi KD ở hai kernel riêng (xem phase_3). Không có lỗi khác; không retry.
- `mlflow.db` do ultralytics sinh ra trong thư mục output (nhỏ, bỏ).
- Lỗi ánh xạ `class_id=8` của RF-DETR (xem trên).

## Đánh giá quy trình
- Tự động tốt: dự đoán → match → ngưỡng → ghi nhãn YOLO-seg → train → eval trong một kernel; RLE/IoU bằng pycocotools nhanh (1100 ảnh y26m 2 phút; RF-DETR-M 6 phút).
- Mong manh: ngưỡng precision 0.90 trên chỉ 100 ảnh tune (thiếu lớp hiếm → không thể cân bằng theo lớp); ánh xạ class_id RF-DETR; cùng 1 seed không phân biệt Δ nhỏ; ECE phụ thuộc sàn điểm.
- Ước lượng full-scale: dự đoán 10–50k ảnh ≈ 1–6 giờ GPU với RF-DETR-L; KD đầy đủ (100 ep, 10k ảnh) ≈ 7.7 phút × (≥6.7 ×) ≈ nhiều giờ/run.

## Đề xuất điều chỉnh kế hoạch/quy trình
1. G3 dùng teacher khác họ (RF-DETR) làm teacher chính; teacher YOLO phải đạt mAP cao hơn rõ rệt (≥ +5 điểm so với student) trước khi dùng.
2. Chọn ngưỡng nhãn giả **theo lớp** (hoặc theo nhóm nhỏ/lớn) trên tune phân tầng ≥ 300 ảnh có lớp hiếm; hiệu chỉnh (temperature/isotonic) trước khi lọc.
3. Chạy KD ≥ 3 seed hoặc bootstrap CI trước khi kết luận G3; ghi baseline có cùng seed cùng số bước (KD có gấp 3 số ảnh/epoch ⇒ gấp 3 số bước — tách ảnh hưởng "thêm bước" bằng baseline 3× epoch).
4. Sửa ánh xạ `class_id` RF-DETR (bỏ id ngoài 0–7) và lưu predictions thô để tái dùng.
5. Thêm ablation "chỉ nhãn thật + 3× bước" và "pseudo từ y26n_960 tự thân" để biết lợi ích đến từ teacher hay từ thêm dữ liệu.
6. Đặt cắt `QUEUED` timeout và chạy GĐ5 theo từng teacher kernel riêng (đã chứng minh giảm rủi ro).
