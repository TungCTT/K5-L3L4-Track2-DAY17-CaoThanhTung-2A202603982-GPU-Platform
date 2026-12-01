# S1 · Nhật ký tối ưu GPU

## 1. Baseline & Profile ban đầu
- Nút thắt quan sát từ profile:ở baseline, CPU dispatch 37.9 ms/step vs CUDA 12.8 ms/step; sau batch128, waiting for data vọt lên 52.3 ms/step
- Số đo baseline:train = 525.20 img/s (19.04s, loss_tail_mean = 1.9023), infer = 1109.70 img/s (p50 = 8.33 ms, p95 = 10.45 ms, cold = 0.184s, agreement = 1.000).

## 2. Các lượt thay đổi (mỗi lượt 1 yếu tố)
- Nút thắt thấy:batch128
- Đổi gì:BATCH_SIZE = INFER_BATCH = 128
- Số trước / sau: train 525 → 1027 img/s, infer 1110 → 2026 img/s
- Vì sao:giảm kernel launch & CPU dispatch; profile lộ data_wait = 52.30 ms

- Nút thắt thấy:gpu_preproc
- Đổi gì:hoàn nguyên NUM_WORKERS = 0
- Số trước / sau: giữ ảnh uint8 32×32 và interpolate/normalize trên GPU → train 1390 img/s
- Vì sao:infer 4629 img/s, agreement = 0.9975

- Nút thắt thấy:batch_collate
- Đổi gì:dùng BatchSampler index cả batch 1 lần
- Số trước / sau: train 1385 img/s, infer 4619 img/s
- Vì sao:cho thấy CPU indexing không còn là nút thắt

- Nút thắt thấy:cudnn_bench → cudnn_infer_only
- Đổi gì:bật cudnn.benchmark = True cả 2 chiều
- Số trước / sau: infer vọt lên 5988 img/s nhưng train chậm (894 img/s)
- Vì sao: do phí autotune 1 epoch ngắn

- Nút thắt thấy:pin_async
- Đổi gì: thêm pin_memory=True, non_blocking=True, zero_grad(set_to_none=True) và bỏ .item() sync mỗi step
- Số trước / sau: train 1395.70 img/s (loss_tail_mean = 1.6523), infer 4651.98 img/s (p95 = 27.52 ms, cold = 0.196s, agreement = 0.9985).
- Vì sao:
## 3. Thay đổi không giúp ích (bắt buộc)
- Tag `workers4`:train 421 img/s, infer 118 img/s, cold = 15.535s — do Windows spawn tạo 4 process, import lại PyTorch và đọc .npz 4 lần.
- Tag `amp`: train 407 img/s, infer 1224 img/s, p95 = 103.88 ms — do GTX 1650 (sm_75, TU117) không có Tensor Core.

## 4. Kết luận & Export (`results/s1.json`)
- Đã export pin_async ra results/s1.json (X_gpu_img_s = 4651.98, T_cold_s = 0.196).