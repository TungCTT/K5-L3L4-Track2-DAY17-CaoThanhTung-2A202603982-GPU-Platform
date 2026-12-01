Phần cứng: NVIDIA GeForce GTX 1650 (4096 MiB VRAM, kiến trúc Turing, Compute Capability 7.5 / sm_75, không có Tensor Core)
Hệ điều hành: Windows 11 (AMD64, 12 CPU threads)
GPU Driver: 581.29 (hỗ trợ tối đa CUDA 13.0)
Runtime & Thư viện tăng tốc: CUDA 12.6, cuDNN 91002
Framework: PyTorch 2.14.1+cu126 trên Python 3.14.2

Câu 1: Driver GPU đóng vai trò cầu nối xuống phần cứng nên phải bằng hoặc mới hơn CUDA Runtime mà PyTorch dùng. Nếu driver cũ hơn, lời gọi khởi tạo CUDA sẽ thất bại ở tầng giao tiếp CUDA Runtime ↔ NVIDIA Driver (lỗi kiểu CUDA driver version is insufficient for CUDA runtime version).
Câu 2: sm_90 là kiến trúc Hopper (mới hơn Turing sm_75). Nếu binary chỉ biên dịch mã máy (SASS/cubin) cho sm_90 mà không kèm PTX tương thích ngược, GPU GTX 1650 không hiểu tập lệnh của sm_90 → lỗi ở tầng thực thi kernel CUDA (no kernel image is available for execution on the device).