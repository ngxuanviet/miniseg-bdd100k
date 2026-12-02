# QA GĐ3 + GĐ5 — Soát độc lập (Pilot-S, A7)

Ngày 2026-12-02. Phạm vi gồm:
- Báo cáo: `reports/phase_3_baseline.md`, `reports/phase_5_kd.md`.
- Kết quả: `results/train_summary.csv`, `results/train_per_class_ap.json`.
- Code kernel: `kaggle/kernels/s3_*`, `kaggle/kernels/s5_*`.
- Log và artifact huấn luyện: `runs/train/**` (`results.csv`, `args.yaml`, `result.json`, `metrics.csv`, `training_config.json`, `pseudo_labels.tar.gz`, `*_kernel.log`).

Không sửa code hay báo cáo của agent khác. Chỉ chạy kiểm tra nhẹ trên CPU: RF-DETR N và M, mỗi model 12 ảnh val; 15 ảnh unlabeled; 12 ảnh val qua `RFDetrPredictor` của harness. Script kiểm tra nằm ở scratchpad của phiên QA, không thuộc repo.

## Kết luận

| Giai đoạn | Kết luận | Lý do chính |
|---|---|---|
| GĐ3 Baseline | **Đạt về quy trình, có vấn đề về diễn giải** | Train và eval tự động, tái lập được. Không rò val: best chọn trên tune (= valid của RF-DETR); val200 chỉ dùng để báo cáo. **Không có lỗi ánh xạ lớp RF-DETR.** Tuy vậy, so sánh khác họ (RF-DETR với YOLO) chưa hợp lệ vì hai bộ eval khác nhau. Trên tune, hai teacher **ngang nhau** (F2). |
| GĐ5 Nhãn giả & KD | **Quy trình đạt; kết luận KD không đạt** (chưa đủ để ra quyết định) | Pipeline nhãn giả đúng: ánh xạ lớp đúng, ngưỡng chọn trên tune, không đụng val/pilot, siêu tham số KD giống baseline. Nhưng `y26n_640_kd_y26m/best.pt` là **checkpoint epoch 1** (F1). Nhiễu do chọn checkpoint xấp xỉ bằng độ lớn Δ. Δ chỉ dựa trên một seed và lẫn yếu tố "gấp 3 số bước". Ở epoch cuối, trên tune, cả 3 run đều bằng nhau (F3). |

## Câu hỏi 1 — Lỗi ánh xạ class-id RF-DETR: **KHÔNG có lỗi dịch lớp**

**Kiểm chứng thực nghiệm.**
- Chạy `RFDETR.from_checkpoint(...).predict(threshold=0.3)` trên 12 ảnh val đầu tiên.
- Ghép mỗi dự đoán với GT có mask IoU lớn nhất (không xét lớp, IoU ≥ 0.5).
- So `class_id` dự đoán với `category_id` của GT.

| model | số cặp ghép | khớp nếu `cat = id+1` (id 0-based) | khớp nếu `cat = id` (id 1-based) | histogram `class_id` |
|---|---|---|---|---|
| rfdetr_seg_n (fine-tune) | 60 | **53/60** | 3/60 | {0:5, 2:92, 3:7, 4:2} |
| rfdetr_seg_m_teacher | 78 | **72/78** | 3/78 | {0:2, 2:104, 3:7, 4:3} |

Các cặp lệch là nhầm lớp thật (car↔truck), không phải dịch lớp: (2,4)×4, (3,4)×4, (4,3)×1. RF-DETR 1.12.1 tự remap `category_id` 1..8 về chỉ số 0..7. `class_names` là `['pedestrian',…,'bicycle']`, `num_classes=8`.

**Mã nhãn giả `s5_kd_rf/kd.py`.**
- `cname(cid)` tra `class_names[cid]` với cid 0-based, sau đó `NAMES.index` → nhãn YOLO 0..7. Đúng.
- Có thêm hai bằng chứng độc lập trong chính kernel:
  - (a) `class_id seen` trên unlabeled là {2: 93294, 0: 21595, 3: 16684, …}. Car (id 2) chiếm ưu thế, đúng phân bố BDD.
  - (b) Precision đạt 0.900 trên tune với điều kiện cùng lớp. Nếu bị dịch lớp, precision chỉ khoảng 0.
- Nhãn giả giải nén từ `runs/train/y26n_640_kd_rfdetr/pseudo_labels.tar.gz` có histogram {0:443, 1:33, **2:5850**, 3:307, 4:90, 5:2, 6:25, 7:26}, khớp báo cáo. 1000 file, tất cả thuộc split `unlabeled`, không file nào thuộc train/tune/val/pilot.

**`class_id=8`.** Head phân lớp có **9 đầu ra** (`enc_out_class_embed: [9,256]`, tức num_classes+1). id 8 là slot thừa không bao giờ được huấn luyện dương. Top-k của rfdetr thỉnh thoảng chọn slot này với điểm thấp. Trên 15 ảnh unlabeled ở ngưỡng 0.01, có 1/3000 det mang id 8, điểm tối đa 0.096. Ở ngưỡng nhãn giả 0.53, số nhãn giả bị gán nhầm thành bicycle thực tế bằng 0. Fallback `cid-1` vẫn là bug, nhưng vô hại ở lần chạy này (F6).

**Harness.** `RFDetrPredictor(..., class_map='ft', label_offset=0)` trên cùng 12 ảnh cho 53/60 khớp, giống hệt rfdetr gốc. `FT_MAP` chỉ có khoá 0..7 nên tự bỏ id 8. **Cảnh báo:** đề xuất 7 của GĐ2 ("`label_offset` nếu đào tạo dùng id 1..8") **không được áp dụng**. `label_offset` phải là 0, nếu đặt 1 sẽ dịch toàn bộ lớp.

⇒ (a) Nhãn giả RF-DETR, (b) ngưỡng/precision/ECE của teacher RF-DETR, (c) đường eval fine-tune của harness **không bị dịch lớp**. Kết quả +0.0155 của `y26n_640_kd_rfdetr` **không sai vì ánh xạ lớp**, nhưng **chưa đáng tin để ra quyết định** vì lý do thống kê (F1, F3).

## Phát hiện (xếp theo mức độ)

### F1 — CAO — `y26n_640_kd_y26m/best.pt` là checkpoint **epoch 1**; Δ KD bị chi phối bởi việc chọn checkpoint
- **Bằng chứng.**
  - Fitness của ultralytics 8.4.225 = mAP50-95(B) + mAP50-95(M) (`metrics.py` w=[0,0,0,1]), tính trên tune trong `runs/train/*/results.csv`.

    | run | epoch của best | fitness best / epoch cuối | tune mask mAP @best | tune mask mAP @ep15 |
    |---|---|---|---|---|
    | y26n_640 | 11 | 0.2850 / 0.2621 | 0.1372 | **0.1247** |
    | y26n_640_kd_rfdetr | 13 | 0.2917 / 0.2787 | 0.1322 | **0.1244** |
    | y26n_640_kd_y26m | **1** | 0.2793 / 0.2711 | 0.1318 | **0.1242** |
  - Như vậy số val200 0.1148 của kd_y26m là của model chỉ sau 1 epoch (khoảng 94 iteration), chưa phải "student đã KD".
  - Ở epoch cuối, trên tune, ba run khác nhau ≤ 0.0005.
  - Đường tune của baseline dao động 0.102–0.137 giữa các epoch liền kề: epoch 7→8 giảm 1.3 điểm, epoch 10→11 tăng 1.9 điểm. Riêng nhiễu do chọn checkpoint đã cỡ ±1.5 điểm, bằng độ lớn Δ KD.
- **Tác động.** Kết luận "pseudo từ y26m làm giảm (−0.0063), từ RF-DETR làm tăng (+0.0155)" và đề xuất 1 của GĐ5 ("G3 dùng teacher khác họ") **không được dữ liệu hỗ trợ**.
- **Sửa (A4).**
  - Báo cáo cả `last.pt` (epoch cố định) lẫn `best.pt`.
  - Với KD, so ở cùng số iteration hoặc epoch cố định.
  - Đánh giá lại `last.pt` của hai run KD nếu output kernel còn (hiện chỉ lưu `best.pt`).
  - Sau này copy cả `last.pt`.

### F2 — CAO — Xếp hạng teacher (RF-DETR-M ≫ y26m) chưa được chứng minh trên nền chung; trên tune hai teacher ngang nhau
- **Bằng chứng.**
  - Val200, mỗi model dùng bộ eval riêng: RF-DETR-M 0.194 (rfdetr/vernier), y26m 0.129 (ultralytics val), chênh 6.5 điểm.
  - Tune: y26m mask 0.168 tại best (ultralytics), RF-DETR-M `val/segm_mAP_50_95` 0.171–0.179 ở epoch 27–29. Chênh ≤ 1 điểm.
  - Cùng code ghép mask IoU≥0.5 trên tune (`result.json → analysis.sweep`):

    | teacher | maxF1 | R@P≥0.8 | R@P≥0.9 |
    |---|---|---|---|
    | y26m | 0.657 | 0.547 | 0.445 |
    | RF-DETR-M | 0.649 | 0.537 | 0.478 |

    Gần như trùng nhau.
  - Khoảng chênh 6.5 điểm trên val có thể đến từ ba nguồn, chưa tách được:
    - (a) khác bộ eval;
    - (b) tune lạc quan cho y26m: tune dùng chung 3 chuỗi video với train và best được chọn trên tune;
    - (c) val bị chuỗi `a91b7555` chi phối (25% instance, F4 của QA1).
- **Tác động.** "Teacher khác họ mạnh hơn rõ rệt" mới chỉ là giả thuyết. Ước lượng cả GĐ3 ("RF-DETR-M +0.07 so với y26n_640") và quyết định chọn teacher ở GĐ5 đều dựa trên số khác nguồn.
- **Sửa (A3 harness, 0 GPU).**
  - Chạy `src/eval` trên val200 cho `rfdetr_seg_n` và `rfdetr_seg_m_teacher` (`class_map=ft`, `label_offset=0`, `num_select=100`, cùng `max_det=100`) và cho cả 6 `best.pt` YOLO.
  - Kèm bootstrap ghép cặp theo cụm video.
  - Chi phí CPU ước tính 3–6 phút mỗi model.

### F3 — CAO (với quyết định G3) — +0.0155 của KD_rfdetr chưa đủ để ra quyết định
- **Bằng chứng.**
  - Chỉ một seed. Chưa có CI.
  - QA1 F6: Δ ghép cặp giữa hai model y26n cho CI95 rộng khoảng 3.7 điểm, CI theo cụm còn rộng hơn. +1.55 nhiều khả năng nằm trong CI.
  - Nhiễu chọn checkpoint ±1.5 điểm (F1).
  - Trên tune ở epoch cuối, Δ = −0.0003.
  - KD có 1500 ảnh/epoch nên chạy khoảng 1410 iteration, so với 480 của baseline (gấp 3 số bước) mà không có baseline cùng số bước. `args.yaml` chỉ khác ở `data/name/save_dir`, tức cấu hình còn lại giống hệt. Lưu ý `optimizer=auto` chọn lr theo số iteration, ở đây vẫn ra AdamW cùng lr.
- **Tác động.** Không thể kết luận "KD giúp", hay "đạt G3 +0.5 mAP".
- **Sửa (A4).** Xem "Thí nghiệm tối thiểu" ở dưới.

### F4 — TRUNG BÌNH — Khác bộ eval RF-DETR và YOLO: định lượng và cách sửa
- **Bằng chứng.**
  - RF-DETR: `eval_max_dets=500`, backend `vernier`, mask upsample về kích thước ảnh gốc (`eval_masks_head_resolution=false`).
    - Với Nano, `num_select=100` nên max_dets 500 **không có tác dụng**.
    - Với Medium, `num_select=200` nên eval tính tới 200 det/ảnh, so với 100 của harness. Đây là lợi thế nhỏ cho Medium, thường < 0.5 điểm khi trung bình có 13.7 GT/ảnh, nhưng chưa đo.
  - YOLO: số ultralytics val cao hơn harness khoảng **+1.35 điểm** mask (y26n_640: 0.121 so với 0.108; nguyên nhân multi_label, đệm ảnh, QA1 F1).
    - So trên nền harness, khoảng cách RF-DETR so với YOLO có thể **rộng thêm** khoảng 1–1.5 điểm, chưa thể hẹp lại.
    - Riêng cặp rfdetr_n (0.159) và y26n_960 (0.166), chênh 0.7 điểm, **có thể đảo thứ hạng**.
  - Đường harness RF-DETR đã được kiểm chứng tái tạo `predict()` gốc (QA1; ở đây 53/60 giống hệt).
  - AP từng lớp của RF-DETR trong `train_per_class_ap.json` là **AP box**, đặt cạnh **AP mask** của YOLO. Báo cáo có ghi chú, nhưng file JSON không có trường nguồn nên dễ bị dùng sai.
- **Sửa (A3).** Như F2. Thêm trường `metric: mask|box` và `eval_source` vào `train_per_class_ap.json`.

### F5 — TRUNG BÌNH — Ngưỡng nhãn giả: không rò val, nhưng precision 0.90 trên tune lạc quan
- **Bằng chứng.**
  - `analyse()` chỉ dùng `coco/tune.json`. Ảnh pseudo là 1000 ảnh `unlabeled`: 0 chuỗi video chung với val/tune, 1 chuỗi chung với train.
  - Best của YOLO và RF-DETR chọn trên tune (`data.yaml` val=tune; rfdetr `valid`=tune, `best_model_metric=map` là box mAP).
  - Pilot và val không dùng.
  - Tuy nhiên, teacher đã được chọn checkpoint trên chính tune, và tune có chuỗi chung với train. Vì vậy precision thật trên unlabeled có khả năng < 0.90.
  - Lớp hiếm trên tune rất ít: motorcycle 2, train 0. Recall@ngưỡng của motorcycle = 0 với cả hai teacher.
- **Sửa (A4/A2).** Đo precision nhãn giả trên `pilot` (50 ảnh có GT, chưa dùng) làm tập held-out. Ở full-scale, tune tách theo video và đủ lớn để chọn ngưỡng theo lớp.

### F6 — THẤP — `class_id=8` và fallback `cid-1`
- **Bằng chứng.** Xem câu hỏi 1. Slot thứ 9 của head có điểm ≤ 0.1, nên không ảnh hưởng nhãn giả ở ngưỡng 0.53. Fallback `cid - 1` sẽ sai nếu id hợp lệ không có trong `class_names`.
- **Sửa (A4).** Bỏ mọi id ∉ [0, num_classes). Assert `class_names == NAMES` khi nạp. Sanity check 1 ảnh có GT: khớp lớp ≥ 80% trên các det đã ghép.

### F7 — THẤP — Đếm GPU-phút không nhất quán; sự cố hàng đợi
- **Bằng chứng.**
  - Cột `gpu_min` trong `train_summary.csv` cộng lại được 117.8. Báo cáo ghi 91.3 phút kernel-wall.
  - Lý do: dòng RF-DETR N/M lấy `train_min` của hai tiến trình chạy song song trong cùng một kernel 48.9 phút. Dòng KD lại lấy kernel-wall (9.7 và 13.74) dù `train_min` là 7.67.
  - Không rõ quota Kaggle tính theo phiên hay theo GPU. Cần một định nghĩa duy nhất.
  - Hàng đợi: `QUEUED` hơn 80 phút do phiên cũ chiếm chỗ (giới hạn 2 phiên GPU batch). Mất 80 phút wall-clock, 0 GPU, và đẩy GĐ5 RF-DETR về sau.
  - Task log GĐ3/5 lần này có timestamp khớp mtime file log (`rfdetr_kernel.log` 11:00, `kd1_kernel.log` 11:17), tốt hơn QA1 F10.
- **Tác động (tự động hoá).** Ở full-scale, nhiều kernel nối tiếp nên một sự cố hàng đợi có thể chặn cả pipeline. Wall-time không ước lượng được nếu không có watchdog.
- **Sửa (orchestrator/A8).**
  - Watchdog: nếu `QUEUED` quá 15 phút thì liệt kê phiên đang chạy, xoá phiên mồ côi, push slug mới. Ghi `queue_min` vào task_log riêng với `gpu_min`.
  - Không bao giờ để hơn 2 kernel GPU cùng lúc.
  - Định nghĩa `gpu_min` = kernel-wall × số GPU được cấp (hoặc theo quota Kaggle), áp cho mọi dòng.

### F8 — THẤP — Ghi chép
- **Bằng chứng.**
  - Tiêu đề bảng GĐ5 ghi "Kernel RF-DETR GĐ3 kẹt hàng đợi → chạy hai chuỗi KD ở hai kernel riêng". `kd.py` của `s5_kd` và `s5_kd_rf` có cùng kích thước (12718 B), chỉ khác `RUN`/biến môi trường, nhưng phiên bản thực sự đã chạy không được lưu.
  - `s5_kd_rf/kd.py` vẫn có `RUN = ('1',)`. Hàm `mask_to_poly` bị định nghĩa hai lần; bản sau ghi đè bản trước, vô hại.
- **Sửa.** Ghi hash của script vào `result.json` của mỗi run.

## Câu hỏi 4 — Các kết luận có vững không, và thí nghiệm tối thiểu để đủ cơ sở ra quyết định

| Kết luận | Mức tin hiện tại | Thí nghiệm tối thiểu |
|---|---|---|
| RF-DETR-M là teacher tốt hơn y26m | **Thấp**. Trên tune hai teacher ngang nhau (F2). | Eval chung bằng `src/eval` trên val200 + bootstrap ghép cặp theo cụm video + chỉ số "bỏ `a91b7555`". Đo precision nhãn giả trên `pilot`. 0 GPU, khoảng 30 phút CPU. |
| KD_rfdetr +0.0155, KD_y26m −0.0063 | **Rất thấp** (F1, F3) | Ma trận {baseline 15 ep (480 it), baseline 45 ep (≈1440 it, cùng số bước), KD_rfdetr, KD_y26m} × **3 seed**, eval `last.pt` ở epoch cố định qua harness. Báo Δ ghép cặp với CI bootstrap cụm, gộp seed (trung bình Δ, sai số chuẩn giữa các seed). 12 run × 5–8 phút ≈ **1.3 GPU-giờ**. Quyết định nếu CI cụm của Δ > 0 và Δ ≥ +0.5 ở cả 3 seed. |
| 960 so với 640 = +0.045 | **Trung bình–khá**. Cùng chiều trên tune (+2.7 điểm mask @best) và val (+4.5). Độ lớn quá 3σ seed khả dĩ. | 2 seed mỗi bên + harness eval + bootstrap ghép cặp cụm. Khoảng 0.4 GPU-giờ. Ghi kèm chi phí latency @960 (khoảng 2.25× pixel). |
| rfdetr_n > y26n_640 | Trung bình (+3.8 điểm, khác bộ eval) | Gộp vào lần eval chung ở trên. |

Ghi chú về cụm: val200 có 159 chuỗi video, chuỗi lớn nhất chiếm 25% instance. CI theo ảnh hẹp hơn CI theo cụm (QA1: [0.093, 0.146] so với [0.091, 0.130] cho mức mAP). **Mọi Δ phải dùng bootstrap ghép cặp theo cụm video**, không dùng bootstrap theo ảnh.

## Câu hỏi 5 — Ngân sách train
- GĐ3 + GĐ5: khoảng 91 phút kernel-wall. Nếu tính tổng train theo GPU thì khoảng 118 phút (F7). Tốt hơn nhiều so với ngân sách ≤ 10 GPU-giờ.
- Thời gian train mỗi lần chạy hợp lý trên T4: y26n 640 15 ep là 4.3 phút; RF-DETR-M 30 ep là 46.9 phút, khoảng 11× YOLO26m với cùng số epoch/ảnh. RF-DETR chiếm 54% GPU của Pilot. Ngoại suy full-scale của A4 (RF-DETR-M khoảng 45 GPU-giờ) hợp lý về bậc độ lớn, nên cần train có resume (T3.0).
- Wall-clock bị chi phối bởi hàng đợi (80 phút) chứ không phải GPU. Đây là rủi ro chính cho tự động hoá (F7).

## Bài học quy trình cho plan v2
1. **Chọn checkpoint là một biến thí nghiệm.** Với tune 100 ảnh, `best.pt` thêm khoảng ±1.5 điểm nhiễu. So sánh bằng `last.pt` ở số iteration cố định, hoặc chọn trên tune lớn và tách theo video. Luôn ghi `best_epoch` vào kết quả.
2. **Một bộ eval duy nhất ngay khi train xong**: kernel train xuất predictions JSON (hoặc trọng số) để harness đánh giá. Không đưa số "tự báo" của thư viện vào bảng so sánh chéo họ.
3. **So sánh KD phải khớp số bước** (baseline cùng số iteration) và có ≥ 3 seed + CI bootstrap cụm. Quyết định G3 chỉ dựa trên CI.
4. **Sanity check ánh xạ lớp bằng GT** cho mỗi checkpoint mới (khớp lớp ≥ 80% trên các det đã ghép), assert `class_names`, bỏ id ngoài khoảng. Đừng suy luận offset từ định dạng dataset: RF-DETR 1.12.1 tự remap 1..8 về 0..7.
5. **Held-out cho ngưỡng nhãn giả**: chọn ngưỡng trên tune, đo precision trên pilot. Tune và teacher không được chọn trên cùng một tập.
6. **Watchdog hàng đợi Kaggle** cùng `queue_min` riêng; một định nghĩa `gpu_min` cho mọi dòng.
7. **Lưu `last.pt`, hash script, và predictions thô của teacher** để có thể đánh giá lại mà không cần GPU.

## Phân công sửa
| ID | Ai sửa | Khi nào |
|---|---|---|
| F1, F3 | Training (A4) | Trước khi chốt G3. Thí nghiệm 3 seed khoảng 1.3 GPU-giờ |
| F2, F4 | Harness (A3) | Ngay, 0 GPU (eval chung RF-DETR và YOLO fine-tune, `label_offset=0`) |
| F5, F6 | A4 (+A2 cho tune theo video) | Plan v2 / full-scale; F6 là fix 2 dòng |
| F7, F8 | Orchestrator / A8 | Ngay |
