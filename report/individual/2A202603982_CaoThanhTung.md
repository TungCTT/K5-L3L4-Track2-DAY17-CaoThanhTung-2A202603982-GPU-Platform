# Báo cáo cá nhân · Lab 17

> Đổi tên file theo `MSSV_HoTen.md`, điền thông tin thật và thay các đoạn hướng dẫn bên dưới bằng phần trình bày của bạn. Không dùng AI viết báo cáo thay mình. Các link có sẵn trỏ đến nơi bạn sẽ tạo bằng chứng; kiểm tra lại trước khi nộp.

## 1. Thông tin học viên

- Họ và tên: Cao Thanh Tùng
- MSSV: 2A202603982
- Lớp: L3 track 2
- Email: 26ai.tungct@vinuni.edu.vn
- Link repo bài nộp: https://github.com/TungCTT/K5-L3L4-Track2-DAY17-CaoThanhTung-2A202603982-GPU-Platform
- Ngày học Day17 theo lịch lớp: 01/12/2026
- Môi trường S1 và laptop S2: Windows 11, GTX 1650 4GB, 12 CPU threads, Python 3.14.2
- Nguồn S1: Số đo GPU thật trên máy local NVIDIA GeForce GTX 1650 (không dùng fixture)

## 2. Tóm tắt cách làm

- Đường đi S1 (525 → 1396 img/s train, 1110 → 4652 img/s infer) → S2 (GIL / spawn / blake2b shard / policy_queue cost 525 vs 32361.6) → S3 (thiết kế 100× 10,000 req/s).
- Đã hoàn thành checkpoint: CP1 - CP5

## 3. Kết quả và bằng chứng

### S1 — GPU
 [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md) và [s1.json](../../results/s1.json).

### S2 — Cụm worker

[dự đoán ban đầu](../../submission/s2/predictions.yaml), [FINDINGS.md](../../submission/s2/FINDINGS.md) và [s2.json](../../results/s2.json).

### S3 — Thiết kế scale

[design.yaml](../../submission/s3/design.yaml)

## 4. Quyết định kỹ thuật

- bỏ NUM_WORKERS=4 và amp, chọn policy_queue thay CPU HPA

## 5. Khó khăn và cách xử lý

- Server cs.toronto.edu reset TLS WinError 10054 khi tải CIFAR-10 → tải qua mirror đúng MD5; lỗi spawn & lambda pickle ở Windows; GTX 1650 thiếu Tensor Core khi bật AMP

## 6. Tự đánh giá

- Kết quả tự kiểm (14/14 status, 22/22 s3 check, 67/67 scripted, còn 33 điểm TA chấm)
- Sử dụng AI: tham khảo khái niệm, hỗ trợ debug/viết code thử nghiệm, kiểm tra tính nhất quán số liệu, còn tôi tự chạy đo trên máy thật và tự viết phân tích

## 7. Tài liệu tham khảo

- tài liệu PyTorch CUDA/Profiler/DataLoader, CIFAR-10 dataset & mirror BCEBos, tài liệu Kubernetes HPA/readinessProbe
