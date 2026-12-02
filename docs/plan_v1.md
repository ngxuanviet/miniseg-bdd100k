# Kế hoạch & Quy trình v1 — Model Compression for Edge Pre-Labeling (Instance Segmentation, BDD100K)

> Phiên bản: v1.2 (2026-12-02) · **Đã chốt: GPU, lưu trữ và dữ liệu dùng Kaggle** · Trạng thái: chờ Kaggle API token (mục 7)
> Mục đích của v1: (1) chốt quy trình đầy đủ, (2) chạy **Pilot-S** (thử nghiệm quy mô nhỏ, tự động bằng agent) để kiểm tra quy trình, (3) dùng kết quả Pilot-S để ra **v2**.

---

## 1. Bài toán & đầu ra

- **Bài toán:** instance segmentation 8 lớp BDD100K (pedestrian, rider, car, truck, bus, train, motorcycle, bicycle), ảnh 1280×720; tập ins-seg: 7k train / 1k val (+2k test không có nhãn công khai).
- **Mục tiêu:** pre-label offline trên laptop **chỉ CPU** hoặc **GPU phổ thông**.
- **Đầu ra theo đề:** model ONNX/TFLite + benchmark latency; chỉ số baseline → pilot: **latency, throughput, mAP drop**.
- **Ràng buộc mặc định (cần bạn xác nhận ở mục 8):**
  - CPU-only: throughput ≥ 3 ảnh/s end-to-end, p95 ≤ 400 ms/ảnh.
  - GPU phổ thông: throughput ≥ 20 ảnh/s.
  - mask mAP50-95 drop ≤ 1.5 điểm so với FP32 cùng model; AP lớp nhỏ (rider/bicycle/motorcycle) drop ≤ 3 điểm.

## 2. Soát lại kế hoạch trước — các điểm đã sửa trong v1

| # | Vấn đề ở bản trước | Sửa trong v1 |
|---|---|---|
| 1 | Sàng lọc độ phân giải chỉ eval ở res thấp → đánh giá thấp model (train ở 640, chạy 480) | GĐ4: eval nhanh ở res thấp để loại; cấu hình được giữ lại **train lại đúng res** trước GĐ6 |
| 2 | Throughput chưa tính I/O và ghi kết quả (RLE/polygon JSON) | Đo **end-to-end pre-label**: đọc ảnh → infer → hậu xử lý → ghi COCO JSON |
| 3 | Pool ảnh chưa nhãn cần tải 100k ảnh (rất nặng) | Pilot-S dùng **2k ảnh test của tập 10k** làm pool chưa nhãn; 100k chỉ dùng ở full-scale nếu G3 cho thấy nhãn giả có lợi |
| 4 | Export TFLite (onnx2tf/TensorFlow) và RF-DETR-Seg → OpenVINO/TFLite có thể lỗi toán tử | Thêm **ma trận tương thích export** là đầu ra bắt buộc của GĐ6; lỗi export = kết quả, không phải chặn |
| 5 | Pilot cần người gán nhãn thật | Pilot-S dùng **chỉ số proxy**: số thao tác sửa ước lượng/ảnh = FN + FP + mask IoU<0.75 (so với GT); pilot người thật để full-scale |
| 6 | Hai bộ eval (Ultralytics vs pycocotools) có thể lệch | T2.1 phải khớp ≤ 0.2 mAP; mọi số báo cáo chỉ từ **một** bộ eval |
| 7 | Latency trên CPU cloud không đại diện laptop | Profile `target` = laptop thật (bạn chạy script) + CPU cloud giới hạn thread/ISA; T2.5 hiệu chỉnh |
| 8 | Chưa có kiểm soát chi phí & tự động hoá | Mỗi lần chạy log thời gian, phần cứng, chi phí; agent có hạn mức |
| 9 | Giấy phép | Ultralytics = AGPL-3.0, RF-DETR = Apache-2.0 → ghi vào báo cáo, quyết định ở G4 |

## 3. Quy trình đầy đủ (full-scale) — 8 giai đoạn, 4 cổng

```
GĐ0 Khởi động ─┬─ GĐ1 Dữ liệu ─────┐
               └─ GĐ2 Harness đo ──┴─ GĐ3 Baseline+Teacher ─[G1]─┬─ GĐ4 Sàng lọc student ─[G2]─┐
                                                                 │                            GĐ5 Teacher+KD ─[G3]─ GĐ6 Nén ─ GĐ7 Benchmark ─[G4]─ GĐ8 Pilot
                                                                 └─ (teacher đạt SLA trên CPU) ───────────────────────► GĐ6
```

| GĐ | Task chính (ID) | Cổng / tiêu chí |
|---|---|---|
| 0 Khởi động | T0.1 ràng buộc · T0.2 profile phần cứng (train/target) · T0.3 repo+env · T0.4 giấy phép · T0.5 ngân sách GPU · T0.6 Docker image chung · T0.7 storage tập trung | — |
| 1 Dữ liệu | T1.1 tải · T1.2 chuyển COCO/YOLO-seg + vẽ kiểm tra · T1.3 thống kê · T1.4 split train/tune/val(đóng băng)/calib · T1.5 pool chưa nhãn + tập pilot | không trùng ảnh giữa các tập |
| 2 Harness | T2.1 eval (mAP mask/box, theo lớp/kích thước/điều kiện, ECE) · T2.2 backend chung PyTorch/ORT/OpenVINO/TFLite/TensorRT · T2.3 bench latency/throughput · T2.4 báo cáo + Pareto · T2.5 hiệu chỉnh cloud↔laptop | lệch eval ≤0.2 mAP; lặp lại bench lệch <5% |
| 3 Baseline | T3.0 train có resume · T3.1 teacher (YOLO26-seg-l/x, RF-DETR-Seg L, D-FINE-seg L) · T3.2 đánh giá teacher · T3.3 student FP32 · T3.4 teacher INT8 trên CPU | **G1**: teacher đạt SLA → bỏ GĐ4–5 |
| 4 Sàng lọc | T4.1 export ONNX × res · T4.2 bench ORT CPU · T4.3 Pareto, giữ 2–3 · T4.4 train lại đúng res | **G2**: ≥1 cấu hình đạt throughput |
| 5 Teacher+KD | T5.1 nhãn giả + ngưỡng theo precision · T5.2 KD ngắn trên 1 student · T5.3 chọn teacher theo **mức tăng của student** · T5.4 KD đầy đủ | **G3**: KD +≥0.5 mAP |
| 6 Nén | T6.1 tối ưu đồ thị/end2end · T6.2 FP16 · T6.3 INT8 PTQ (NNCF/ORT QDQ/TRT/TFLite) · T6.4 mixed precision · T6.5 QAT · T6.6 pruning (tuỳ chọn) · T6.7 kiểm tra sai lệch · T6.8 ma trận tương thích export | — |
| 7 Benchmark | T7.1 chạy ma trận · T7.2 Pareto & chọn theo profile · T7.3 độ bền (đêm/mưa/vật nhỏ) · T7.4 báo cáo | **G4**: duyệt cấu hình |
| 8 Pilot | T8.1 CLI pre-label → CVAT/Label Studio · T8.2 import · T8.3 A/B người gán nhãn · T8.4 báo cáo cuối | — |

Ước lượng full-scale: 9–11 tuần, ≈150–300 GPU-giờ (≈$100–600).

## 4. Pilot-S — thử nghiệm quy mô nhỏ để đánh giá quy trình

**Mục tiêu:** không tìm model tốt nhất, mà trả lời: *mỗi task có chạy được tự động không, tốn bao lâu/bao nhiêu tiền, hỏng ở đâu, số đo có tin được không, và cần sửa gì trong quy trình.*

| Hạng mục | Full-scale | Pilot-S |
|---|---|---|
| Train | 6.5k | **500** ảnh |
| Tune / Val | 500 / 1k | **100 / 200** |
| Calib | 500 | **100** (lấy từ train) |
| Pool chưa nhãn | ~90k | **1k** (từ test 10k) |
| Tập pilot | 300–500 | **50** (từ val, có GT để tính proxy) |
| Student | 6 | **YOLO26n-seg, YOLO11n-seg, RF-DETR-Seg-N** |
| Teacher | 4 | **YOLO26m-seg** (cùng họ) + **RF-DETR-Seg M** (khác họ, nếu cài được) |
| Epoch | đầy đủ | **10–15** (đủ để có tín hiệu, không để hội tụ) |
| Độ phân giải | 640/512/480 | **640, 480** |
| Runtime | 5 | PyTorch, ORT FP32/INT8, OpenVINO FP32/INT8, TFLite FP32/INT8, TensorRT FP16 (trên GPU thuê/Colab) |
| Profile đo | laptop + GPU consumer | CPU container (giới hạn 4 thread) + GPU (Colab/thuê) + **laptop của bạn (tuỳ chọn)** |

**Tiêu chí đánh giá quy trình (đầu ra chính của Pilot-S):**
1. Tỷ lệ task chạy xong tự động / cần can thiệp / thất bại.
2. Thời gian & chi phí thực tế mỗi task → ngoại suy cho full-scale.
3. Độ tin cậy số đo: eval khớp ≤0.2 mAP; bench lặp lại lệch <5%.
4. Ma trận tương thích export (model × runtime × precision).
5. Tín hiệu sớm (không kết luận): xếp hạng student, mAP drop INT8, KD có giúp không.
6. Danh sách điều chỉnh → **plan_v2.md**.

## 5. Tổ chức agent (model vừa đủ cho từng việc)

| Agent | Model | Phụ trách | Lý do chọn model |
|---|---|---|---|
| **Orchestrator** (phiên chính) | Opus | Điều phối, quyết định ở cổng, tổng hợp, slide cuối | Cần suy luận tổng thể |
| **A1 Infra** | Haiku | Cài môi trường, kiểm tra mạng, Docker | Việc cơ học, rõ ràng |
| **A1b Kaggle runner** | Haiku | Đóng gói kernel, `kaggle kernels push`, theo dõi trạng thái, tải output, tạo/cập nhật dataset; mọi kernel và dataset để **private** | Lặp lệnh theo quy trình cố định |
| **A2 Data** | Sonnet | T1.1–T1.5: chuyển BDD→COCO/YOLO, chia tập, thống kê, ảnh kiểm tra | Logic định dạng mask dễ sai |
| **A3 Harness** | Sonnet | T2.1–T2.5: eval, backend chung, bench, Pareto | Code chính xác, nhiều backend |
| **A4 Training** | Sonnet | GĐ3, GĐ5: fine-tune, nhãn giả, KD, resume | Cấu hình train/KD |
| **A5 Compression** | Sonnet | GĐ4 export, GĐ6 FP16/INT8/mixed/QAT, ma trận tương thích | Xử lý lỗi export |
| **A6 Bench runner** | Haiku | Chạy ma trận benchmark, gom CSV | Lặp lệnh theo danh sách |
| **A7 Reviewer/QA** | Opus | Soát độc lập mỗi báo cáo giai đoạn: số liệu có hợp lý, có rò rỉ dữ liệu, bug eval | Cần phản biện sâu, tìm lỗi tinh vi |
| **A8 Reporter** | Haiku | Viết báo cáo giai đoạn theo template từ log/CSV | Tóm tắt có cấu trúc |

**Luồng mỗi bước GPU:** chạy thử nhanh trên CPU trong container → A1b push kernel lên Kaggle → chờ chạy xong → tải output → QA soát.

**Luồng mỗi giai đoạn:** agent thực hiện → `reports/phase_X.md` → A7 soát → Orchestrator quyết định cổng → giai đoạn tiếp. Thất bại 2 lần cùng task → dừng, ghi sự cố, hỏi bạn.

**Template báo cáo giai đoạn:** Mục tiêu · Đã làm (task, trạng thái) · Kết quả số · Thời gian/chi phí · Sự cố & cách xử lý · Nhận xét của QA · **Đề xuất điều chỉnh kế hoạch**.

**Báo cáo cuối:** slide HTML gồm: bối cảnh → quy trình → kết quả từng giai đoạn → Pareto & ma trận tương thích → chi phí thực tế & ngoại suy → vấn đề quy trình → thay đổi đề xuất cho v2.

## 6. Cấu trúc repo dự kiến

```
configs/        # 1 file / thí nghiệm
data/           # (DVC) raw, coco, yolo, splits
src/data/  src/eval/  src/infer/backends/  src/bench/  src/train/  src/compress/  src/prelabel/
notebooks/      # notebook Colab sinh tự động (nếu dùng Colab)
runs/           # log, checkpoint (đồng bộ storage)
reports/        # phase_0..8.md, qa_*.md, slides/
docs/           # plan_v1.md, plan_v2.md
```

## 7. Kết nối bên ngoài — cần bạn cung cấp

| # | Hạng mục | Cần cho | Bạn cung cấp gì | Ghi chú |
|---|---|---|---|---|
| E1 | **Dữ liệu BDD100K** | GĐ1 (bắt buộc) | Không cần làm gì thêm: agent tìm bản BDD100K công khai trên Kaggle và kiểm tra (ảnh 10k 7k/1k/2k, nhãn `ins_seg` RLE/bitmask, khớp ảnh–nhãn, 8 lớp, vẽ thử). Không đạt → bạn tải gói 10k + ins_seg chính thức, upload thành Kaggle dataset **private** | Giấy phép BDD100K (phi thương mại/nghiên cứu) vẫn áp dụng. Pilot-S không cần 100k ảnh |
| E2 | **GPU: Kaggle kernels** | GĐ3, GĐ5, QAT, TensorRT | Tài khoản Kaggle đã xác minh số điện thoại + API token trên máy này (`~/.kaggle/kaggle.json`, quyền 600) | Agent tự `kernels push/status/output`. Quota khoảng 30 GPU-giờ/tuần, mỗi phiên ≤12 giờ, rất ít phiên song song |
| E3 | **Storage: Kaggle datasets private** | Chuyển dữ liệu, code, checkpoint giữa các bước | Không cần thêm (dùng token ở E2) | Output kernel này làm input kernel sau; checkpoint quan trọng lưu thành dataset có phiên bản. Output ≤ ~20 GB |
| E4 | **Mạng của môi trường cloud này** | Tải package, trọng số pretrained | Duyệt yêu cầu mở host khi agent cần (ví dụ github.com release assets, huggingface.co, host chứa dữ liệu) | Mình sẽ kiểm tra trước và xin mở đúng host cần thiết |
| E5 | **Laptop đích** (tuỳ chọn cho Pilot-S, bắt buộc cho full-scale) | T2.5, GĐ7 | Thông số CPU/RAM/GPU/OS; chạy 1 script benchmark mình đóng gói và gửi lại CSV | Số liệu cuối phải từ máy thật |
| E6 | Git repo (tuỳ chọn) | Lưu code/báo cáo lâu dài | Repo GitHub private để push | Container là tạm thời — không push thì mất |
| E7 | Experiment tracking (tuỳ chọn) | Log thí nghiệm | W&B API key; nếu không, dùng MLflow cục bộ (không cần key) | Pilot-S mặc định MLflow cục bộ |
| E8 | Ngân sách | Kiểm soát quota | Hạn mức GPU-giờ cho Pilot-S | Đề xuất ≤ 10 trong khoảng 30 GPU-giờ/tuần của Kaggle |

## 8. Quyết định cần bạn chốt trước khi chạy Pilot-S

1. Ràng buộc ở mục 1 có đúng không (throughput/latency/mAP drop)?
2. GPU: **thuê có SSH** hay **Colab**?
3. Cách đưa dữ liệu BDD100K vào (Drive/bucket/upload)?
4. Có laptop đích để chạy benchmark không, thông số?
5. Có cần đẩy code lên GitHub không?
6. Giấy phép AGPL (Ultralytics) có chấp nhận cho mục đích dự án không?

## 9. Lộ trình Pilot-S (sau khi có E1–E3)

| Bước | Nội dung | Agent | Thời gian ước lượng |
|---|---|---|---|
| S0 | Kiểm tra môi trường, mạng, GPU, storage | A1 | 0.5 giờ |
| S1 | Dữ liệu Pilot-S + báo cáo GĐ1 | A2 → A7 | 1–2 giờ |
| S2 | Harness + kiểm tra khớp eval + báo cáo GĐ2 | A3 → A7 | 2–4 giờ |
| S3 | Train teacher/student (GPU) + báo cáo GĐ3 | A4 → A7 | 3–6 giờ GPU |
| S4 | Export + sàng lọc + báo cáo GĐ4 | A5, A6 → A7 | 1–2 giờ |
| S5 | Nhãn giả + KD ngắn + báo cáo GĐ5 | A4 → A7 | 2–4 giờ GPU |
| S6 | Nén INT8/FP16 + ma trận tương thích + báo cáo GĐ6 | A5 → A7 | 2–3 giờ |
| S7 | Benchmark đủ ma trận + Pareto + báo cáo GĐ7 | A6, A3 → A7 | 1–2 giờ |
| S8 | Pre-label proxy trên 50 ảnh + báo cáo GĐ8 | A3 → A7 | 0.5 giờ |
| S9 | Tổng hợp, slide HTML, **plan_v2.md** | Orchestrator, A8 | 1 giờ |

## 10. Kết quả S0 (2026-12-02) và điều chỉnh v1.2

**S0 đạt toàn bộ.** Kernel private trên Kaggle chạy qua API, GPU **Tesla T4 ×2**, 4 CPU, khoảng 6 phút.

| Kiểm tra | Kết quả |
|---|---|
| Dataset | `hngbimnh/bdd100k-images-10k` (ảnh) + `mohotta/bdd100k-ins-seg-labels-trainvalx` (nhãn: bitmasks + `rles/` + `polygons/` JSON) |
| Số ảnh train/val/test | 7000 / 1000 / 2000 ✅ |
| Ảnh ↔ mask | Khớp 100%, không thiếu, không thừa ✅ |
| Mask | RGBA 720×1280, giải mã được 100% ✅ |
| Instance trong val | 12.996: car 83,7%, pedestrian 9%, truck 4,1%, bus 1,7%, bicycle 99, motorcycle 47, rider 45, **train 7** |
| Vật thể nhỏ (<32² px ở 1280×720) | **54%**, vừa 31%, lớn 15% |

**Điều chỉnh do dữ liệu:**
1. **AP theo lớp hiếm không ổn định** (train chỉ có 7 instance trong val, rider 45). Báo cáo AP lớp hiếm kèm khoảng tin cậy bootstrap. Ràng buộc "drop ≤ 3 điểm" áp dụng cho **nhóm gộp** `two-wheel` (rider + bicycle + motorcycle), bỏ lớp `train` khỏi ràng buộc.
2. **54% vật thể nhỏ ở ảnh gốc.** Ở input 640, các vật thể này còn dưới 16 px. Giảm độ phân giải rủi ro rất cao. Thêm cấu hình **960 và 1280** vào sàng lọc. Nếu mAP vật thể nhỏ sụp, cân nhắc **chia ảnh thành ô (tiling) 2×1** như một biến thể.
3. Có sẵn JSON polygon và RLE nên GĐ1 chuyển thẳng sang COCO và YOLO-seg, không cần giải mã bitmask.
4. GPU qua API hoạt động bình thường dù giao diện web chưa chọn được Accelerator, nên không chặn tiến độ.
