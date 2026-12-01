# LogiX-VN Parcel Vision Classifier (100x Scale)


## 1. Ứng dụng và tải
Dịch vụ LogiX-VN Parcel Vision Classifier (ResNet-18 64×64). Nêu rõ giả định 1 trạm (1×) = 4 băng chuyền × 25 kiện/s = 100 req/s → 100 trạm = 10,000 req/s peak, trung bình 2,500 req/s (peak_to_avg = 4.0), SLO p95 <= 200 ms, và kịch bản nếu tải vượt giả định.
## 2. Nút thắt nằm ở đâu, và bạn biết bằng cách nào
X_gpu = 4651.98 img/s (batch 128, p95 = 27.52 ms, T_cold = 0.196s cho warmup Python); cho thấy tiền xử lý ảnh/JSON ở CPU có thể thành nút thắt nếu chạy Python đơn luồng (data_wait tăng ở batch128 trong S1) và scaling process ở S2 (s ≈ 0.205, w1 đạt 3.29× ở 8 process; w3 IO-bound đạt 7.62× với async).
## 3. Sizing
api-gateway: ceil(10000 / (2000 × 0.7)) = 8 (min 2), L = 10000 × 0.008 = 80, headroom 10000 × 3.0 = 30,000 req trong thời gian cold start (cần giữ replicas_min = 2 / warm buffer).
preprocess-workers: ceil(10000 / (1250 × 0.7)) = 12 (min 3), L = 10000 × 0.015 = 150, headroom 10000 × 5.0 = 50,000.
resnet18-gpu-infer: ceil(10000 / (4651.98 × 0.7)) = 4 (min 1), L = 10000 × 0.04 = 400, headroom 10000 × 15.0 = 150,000 (nêu rõ vì sao thực tế K8s cold_start_s = 15.0s cho pull/nạp VRAM + warmup dù warmup trong Python ở S1 là 0.196s).
## 4. Kiến trúc (vẽ đi)
Luồng Camera/Station → api-gateway (Deployment, scale concurrency) → queue / preprocess-workers (Deployment, scale queue_depth) → resnet18-gpu-infer (InferenceService/Deployment, scale parcel_infer_queue_depth).
Lý do không dùng CPU HPA cho tầng GPU/IO: policy_cpu đứng yên, p95_wait_s = 164s vs policy_queue = 1s.
## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào
Chọn NVIDIA-T4 (1 GPU/replica, dedicated)
Lý do chọn dedicated thay vì time-slicing/MPS/MIG: Mô hình nhỏ chạy batch 128 đã tận dụng tốt GPU và cần cô lập p95 ≤ 200 ms; có thể nêu thêm cơ chế quota (ví dụ Kueue / ResourceQuota) nếu dùng chung cụm nhiều team.
## 6. Manifest (đặt trong manifests/)
01-gpu-inference-deployment.yaml (GPU integer, BATCH_SIZE=128, readinessProbe /readyz chỉ xanh sau khi nạp weights + warmup), 02-gpu-service-hpa.yaml (External metric parcel_infer_queue_depth target 400, stabilizationWindowSeconds: 30 ở scaleDown để tránh thrashing), 03-preprocess-gateway.yaml.
## 7. Khi nó hỏng
burst nhanh hơn cold start 15s; frame lỗi/quá khổ 4K gây CPU stall hoặc CUDA OOM; mất/preempt 1 trong 4 GPU pod lúc peak — kiểm chứng lại con số 10000 / (3 × 4651.98) ≈ 71.7% < 100% nên 3 pod còn lại gánh tạm không sập
## 8. Chi phí và một phương án rẻ hơn
$0.35/GPU-giờ, min 24 GPU-giờ/ngày (1 pod × 24h = $8.40/ngày), peak 96 GPU-giờ/ngày (nếu 4 pod chạy cả 24h = $33.60/ngày), và $0.000058 / 1,000 request

Phương án rẻ hơn: TensorRT/ONNX FP16 tận dụng Tensor Core trên T4 để tăng X_gpu hoặc gom batch lớn hơn / spot instance + pre-warm theo lịch 