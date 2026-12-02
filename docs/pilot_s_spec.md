# Pilot-S — Đặc tả chung cho mọi agent

Đọc file này trước khi làm. Kế hoạch đầy đủ: `docs/plan_v1.md` (v1.2). Mục tiêu Pilot-S là **đánh giá quy trình** (task nào tự động được, tốn bao lâu, hỏng ở đâu, số đo có tin được không), không phải tìm model tốt nhất.

## 0. Quy tắc bắt buộc
- Thư mục gốc dự án: `/root/projects/project-build-phase`. Python: `.venv/bin/python`, Kaggle CLI: `.venv/bin/kaggle`.
- **Không bao giờ in, cat, log hay commit nội dung `~/.kaggle/kaggle.json`.** Lấy username bằng code: `json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['username']`. Khi in output của lệnh kaggle có chứa username, thay bằng `<user>`.
- **Không chạy `git commit/push`**. Orchestrator sẽ commit.
- Mọi Kaggle kernel và dataset phải `"is_private": true`.
- Thất bại 2 lần ở cùng một bước → dừng bước đó, ghi lại lỗi và cách đã thử, chuyển sang việc khác hoặc kết thúc kèm báo cáo. Không lách bằng cách đổi định nghĩa chỉ số.
- Ghi **mọi** task vào `results/task_log.csv` (append): `phase,task_id,agent,start_utc,end_utc,wall_min,gpu_min,status,notes` với `status ∈ {auto, intervened, failed, skipped}`. `intervened` = phải sửa tay/thử lại do lỗi không lường trước.
- Máy local ("laptop giả lập", profile `cpu_sim`): Xeon 8171M 4 vCPU (AVX-512, không VNNI/AMX), RAM 7.8 GB, không GPU, KVM. **Cẩn thận RAM**: không chạy song song 2 việc nặng.

## 1. Kaggle
- Đã kiểm chứng: kernel push qua API với `"enable_gpu": true` → Tesla T4 ×2, 4 CPU. Mẫu: `kaggle/kernels/s0_check/`.
- Dataset gắn vào kernel xuất hiện ở `/kaggle/input/datasets/<owner>/<slug>/...`. Output của kernel khác (`kernel_sources`) cũng nằm dưới `/kaggle/input/` — **luôn tìm bằng `os.walk`**, không hard-code.
- Cần cài package/tải trọng số → `"enable_internet": true`.
- Nguồn dữ liệu: ảnh `hngbimnh/bdd100k-images-10k` (`bdd100k/images/10k/{train,val,test}`), nhãn `mohotta/bdd100k-ins-seg-labels-trainvalx` (`bdd100k/labels/ins_seg/{rles,polygons}/ins_seg_{train,val}.json`, `bitmasks/{train,val}/*.png` RGBA: R=category id, B*256+A=instance id).
- Theo dõi: `kaggle kernels status <user>/<slug>` mỗi 30–60 s; xong thì `kaggle kernels output <user>/<slug> -p <dir>`. Ghi `gpu_min` = thời gian chạy kernel GPU (từ log hoặc ước lượng theo status).
- Quota ~30 GPU-giờ/tuần; **ngân sách Pilot-S ≤ 10 GPU-giờ**. Mỗi kernel tự giới hạn thời gian (time-box trong code).

## 2. Dữ liệu Pilot-S (seed 42)
| Split | Số ảnh | Nguồn |
|---|---|---|
| train | 500 | official train, có bổ sung ảnh chứa lớp hiếm (rider/motorcycle/bicycle/train) |
| tune | 100 | official train, rời train |
| calib | 100 | tập con của train (cho PTQ) |
| val | 200 | official val, ngẫu nhiên — **đóng băng, chỉ để báo cáo** |
| pilot | 50 | official val, rời val (có GT để tính chỉ số proxy) |
| unlabeled | 1000 | official test (không nhãn) |

Lớp (thứ tự cố định): `0 pedestrian, 1 rider, 2 car, 3 truck, 4 bus, 5 train, 6 motorcycle, 7 bicycle`. COCO `category_id` = chỉ số + 1.

Bố cục local `data/pilot_s/` (gitignored):
```
images/{train,tune,calib,val,pilot,unlabeled}/*.jpg
coco/{train,tune,val,pilot}.json          # segmentation = RLE (COCO), iscrowd theo thuộc tính crowd
yolo/{images,labels}/{train,tune,val,pilot}/ + data.yaml
rfdetr/{train,valid,test}/ (+ _annotations.coco.json)   # valid=tune, test=val
```
Danh sách tên ảnh mỗi split: `configs/splits/<split>.txt` (commit được).

## 3. Model Pilot-S
- Student: `yolo26n-seg`, `yolo11n-seg`, `rfdetr-seg nano` (tên lớp theo phiên bản `rfdetr` cài được).
- Teacher: `yolo26m-seg` (cùng họ), `rfdetr-seg medium` (khác họ).
- Nếu model nào không có trong phiên bản thư viện → dùng bản gần nhất, **ghi rõ thay thế**.
- Train: student 15 epoch, teacher 30 epoch (Pilot-S, không cần hội tụ). imgsz 640; thêm `yolo26n-seg` @960 để thử bước "train lại đúng độ phân giải".

## 4. Đánh giá (một bộ eval duy nhất: `src/eval/`)
- pycocotools trên `coco/val.json` (200 ảnh) ở độ phân giải gốc 1280×720: mask mAP50-95, mAP50, box mAP, AP small/medium/large, AP từng lớp, `ap_two_wheel` = trung bình AP(rider, motorcycle, bicycle). Tuỳ chọn `--ci`: bootstrap theo ảnh 200 lần cho AP lớp và two_wheel.
- Eval mAP: conf ≥ 0.001, max_det 100. Pre-label/proxy: ngưỡng conf chọn trên `tune` (max F1 @ mask IoU 0.5).
- Kiểm chứng: mAP của bộ eval này lệch ≤ 0.2 so với `ultralytics val` cùng model (cùng tập, cùng imgsz); nếu lệch hơn phải giải thích.

## 5. Đo tốc độ (`src/bench/`)
- `lat_infer`: chỉ forward (tensor đã tiền xử lý vào, output thô ra).
- `lat_e2e`: đọc JPEG → tiền xử lý → infer → hậu xử lý → mask ở độ phân giải gốc dạng RLE.
- `thr_img_s`: pre-label 200 ảnh val, ghi COCO results JSON, tính theo wall time, batch 1, 4 thread.
- Warm-up 20, đo 100 lần, lặp 3 lần → báo median các lần lặp và độ lệch (%). p50/p95. `peak_rss_mb`, `model_size_mb`.
- Profile `cpu_sim`: chạy hai chế độ `isa=default` và `isa=avx2` (thử `ONEDNN_MAX_CPU_ISA=AVX2` và `OV_CPU_...` nếu có; **kiểm chứng xem biến có tác dụng không** với từng runtime, ghi lại). Profile `gpu_t4`: Kaggle T4 (PyTorch FP16, TensorRT FP16 nếu cài được).

## 6. File kết quả (commit được)
- `results/matrix.csv`: `model,family,train_imgsz,eval_imgsz,runtime,precision,hw_profile,isa,mask_map,mask_map50,box_map,ap_small,ap_medium,ap_large,ap_two_wheel,ap_per_class_json,lat_infer_p50,lat_infer_p95,lat_e2e_p50,lat_e2e_p95,thr_img_s,repeat_spread_pct,peak_rss_mb,model_size_mb,notes`
- `results/export_matrix.csv`: `model,target,status(ok|fail|skipped),seconds,error_summary`. Target: `onnx_fp32, ort_int8_qdq, openvino_fp32, openvino_fp16, openvino_int8_nncf, tflite_fp32, tflite_fp16, tflite_int8, tensorrt_fp16`.
- `results/task_log.csv` (mục 0).
- Trọng số/model lớn để trong `runs/` (gitignored theo đuôi file).

## 7. Báo cáo giai đoạn — `reports/phase_<N>_<tên>.md`
```
# GĐ<N> — <tên> (Pilot-S)
## Mục tiêu
## Đã làm (bảng: task_id | mô tả | trạng thái auto/intervened/failed/skipped | thời gian | GPU-phút)
## Kết quả số (bảng, dẫn nguồn file results/…)
## Sự cố & cách xử lý
## Đánh giá quy trình (task nào tự động tốt, chỗ nào mong manh, ước lượng full-scale)
## Đề xuất điều chỉnh kế hoạch/quy trình (đánh số, cụ thể)
```
Viết tiếng Việt, ngắn gọn, số liệu phải truy được về file kết quả.
