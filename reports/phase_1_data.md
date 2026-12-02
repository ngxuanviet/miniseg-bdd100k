# GĐ1 — Dữ liệu (Pilot-S)

## Mục tiêu
Dựng bộ dữ liệu Pilot-S (spec mục 2) trên Kaggle từ BDD100K 10k + nhãn ins_seg RLE, mang về `data/pilot_s/`, kiểm tra độ trung thực chuyển đổi (RLE → COCO / YOLO-seg / RF-DETR).

## Đã làm
| task_id | mô tả | trạng thái | thời gian | GPU-phút |
|---|---|---|---|---|
| T1.2 | Sampling seed 42 (train 500 có boost lớp hiếm, tune 100, calib 100, val 200, pilot 50, unlabeled 1000) | auto | ~22 phút (gồm viết kernel); kernel chạy 3.3 phút | 0 (CPU) |
| T1.3 | COCO json (RLE nén) cho train/tune/val/pilot | auto | trong cùng kernel | 0 |
| T1.4 | YOLO-seg + `data.yaml` (val=tune) + `data_valreport.yaml` (val=val) + layout rfdetr | auto | trong cùng kernel | 0 |
| T1.5 | Tải output (tar 223 MB), giải nén, kiểm tra local, ghi splits/viz | auto | ~8 phút | 0 |

Kernel `ngxuanviet/s1-pilot-data` (private, CPU, internet bật nhưng không cần pip): chạy thành công ngay lần đầu, 195 s. Không dùng GPU.

## Kết quả số
Nguồn: `runs/s1/s1_report.json`. Số instance (kể cả `iscrowd`; không có nhãn crowd nào trong 4 split — `attributes` rỗng):

| split | ảnh | instance | ped | rider | car | truck | bus | train | moto | bike | small/medium/large |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 500 | 6677 | 846 | 88 | 5123 | 298 | 122 | 11 | 78 | 111 | 3649/2104/924 |
| tune | 100 | 1247 | 133 | 3 | 1025 | 54 | 19 | 0 | 2 | 11 | 668/406/173 |
| val | 200 | 2736 | 270 | 15 | 2255 | 108 | 50 | 2 | 9 | 27 | 1480/910/346 |
| pilot | 50 | 552 | 40 | 2 | 466 | 34 | 8 | 0 | 1 | 1 | 285/169/98 |

Ảnh chứa lớp hiếm trong train: rider 56, motorcycle 51, bicycle 55, train 10 (boost chọn 68 ảnh).
Calib 100 ⊂ train, unlabeled 1000 từ test (không nhãn). Số file: images 1950, yolo labels 850, rfdetr train/valid/test = 500/100/200 (+ `_annotations.coco.json`).

Độ trung thực chuyển đổi:
- COCO: decode bằng pycocotools cho shape 720×1280 (300 ann đầu mỗi split, 0 lỗi); bbox/area tính từ mask.
- YOLO polygon → raster so với RLE (11 206 instance): IoU mean 0.9997, p1 0.994, p5 1.0, min 0.68; dưới 0.8: 2; dưới 0.9: 5.
  Phương pháp: contour ngoài (CHAIN_APPROX_SIMPLE), tối đa 12 phần lớn nhất, ghép bằng thuật toán `merge_multi_segment` của ultralytics (112 instance nhiều phần: train 62, tune 8, val 42, pilot 6); bỏ lỗ; bỏ crowd (không có). Loại 6 instance suy biến (train 2, val 4).
- RLE vs PNG bitmask (50 ảnh val, 755 instance): IoU từng instance mean 1.000 / min 1.000, IoU hợp pixel mean 0.9996 (min 0.981), lớp khớp 100%, lệch số instance ở 1/50 ảnh (RLE ít hơn 1).
- 12 ảnh overlay: `reports/assets/s1/` (640 px).

## Sự cố & cách xử lý
- Nhãn có thêm lớp `trailer` (train 108, val 8) và `caravan` (359 / 52) ngoài 8 lớp của spec → bị bỏ qua (train 44, tune 4, val 12, pilot 8 instance). Chúng nằm ngoài tập lớp nên mô hình sẽ coi là nền; ảnh hưởng nhỏ nhưng ghi nhận.
- Có instance mask diện tích 0 (train 24, tune 1, val 5, pilot 1): bỏ khỏi COCO và YOLO.
- Hardlink (images → yolo/rfdetr) sống sót qua tar (nlink=4 sau giải nén) nên `data/pilot_s` chỉ 211 MB.
- Không có lỗi kernel, không retry.

## Đánh giá quy trình
- Tự động tốt: toàn bộ chuỗi sampling → chuyển đổi → QC chạy tự động một lần; tar một file tránh vấn đề số file output.
- Mong manh: giả định cấu trúc JSON (đã in cấu trúc trong log để kiểm tra); lớp phụ ngoài spec; ultralytics nhận đường dẫn ảnh qua symlink dễ sai nhãn nên dùng hardlink từng file (không dùng symlink thư mục).
- Full-scale: ước lượng 3× (kernel ~10–20 phút CPU cho vài nghìn ảnh), bước chặn là tải/giải nén tar vài GB.

## Đề xuất điều chỉnh
1. Lớp hiếm quá thưa trong tune/val/pilot (tune: train 0, rider 3, motorcycle 2; val: train 2, motorcycle 9, rider 15; pilot: gần như không có) → AP từng lớp và `ap_two_wheel` trên val rất nhiễu; báo CI bootstrap bắt buộc và đừng diễn giải lớp `train`. Ở full-scale nên lấy mẫu phân tầng cho val/tune/pilot (boost lớp hiếm như train) hoặc dùng cả 1000 ảnh val.
2. Quyết định về `trailer`/`caravan`: map vào `truck` hoặc ignore-region; cần chốt ở kế hoạch (hiện bỏ).
3. Giữ `data.yaml` với val=tune; mọi báo cáo cuối dùng `data_valreport.yaml`, tránh sửa tay.
4. Thêm kiểm tra tự động `bbox ⊂ ảnh` và hash split rời nhau trong CI của quy trình.
