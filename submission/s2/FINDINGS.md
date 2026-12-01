# S2 · Phân tích thực nghiệm cụm worker

## 1. Dự đoán vs Số đo thực tế (`matrix`)
| Workload | Mode | Dự đoán | Đo thực tế | Chênh lệch & Giải thích |
|---|---|---:|---:|---|
|W1 (Python thuần)|	threads|	1.0×|	5.526s (vs 5.844s)|	1.06×|	GIL giữ chặt Python bytecode → không tăng tốc|
|W1 (Python thuần)|	processes|	1.5×|	1.661s|	3.52×|	Đoán quá thấp (1.5×) vì sợ phí spawn, thực tế thời gian chạy ~5.8s đủ lớn để bù chi phí spawn 8 process|
|W1 (Python thuần)|	async|	1.0×|	5.116s|	1.14×|	Vẫn chạy trên 1 event loop / 1 thread nên bị chặn CPU|
|W2 (sha256 C-lib)|	threads|	2.0×|	0.559s (vs 3.120s)|	5.58×|	hashlib nhả GIL khi băm buffer lớn nên scale rất tốt trên 12 logical CPU, không tốn phí spawn|
|W2 (sha256 C-lib)|	processes|	0.5×|	1.853s|	1.68×|	Nhanh hơn tuần tự nhưng thua xa threads (1.85s vs 0.56s) do overhead spawn + truyền dữ liệu/pickle|
|W2 (sha256 C-lib)|	async|	1.0×|	3.026s|	1.03×|	Không có await IO thực thụ, vẫn chặn CPU|
|W3 (Remote 60 ms)|	threads|	6.0×|	0.937s (vs 6.900s)|	7.37×|	IO-bound nhả GIL khi chờ socket|
|W3 (Remote 60 ms)|	processes|	3.0×|	1.960s|	3.52×|	Chờ IO song song nhưng bị cộng thêm ~1s khởi tạo 8 process|
|W3 (Remote 60 ms)|	async|	7.0×|	0.906s|	7.62×|	Nhẹ nhất cho IO-bound với Semaphore(8)|
## 2. Đường cong scaling & Định luật Amdahl (`W1`)
- Công thức: S(n) = 1 / (s + (1 - s)/n)
- Giá trị s ước tính từ n = 1, 2, 4, 8:
n = 1: 5.969s (1.00×)
n = 2: 3.419s (1.75×, hiệu suất 87.3%) → s ≈ 0.146
n = 4: 2.346s (2.54×, hiệu suất 63.6%) → s ≈ 0.191
n = 8: 1.816s (3.29×, hiệu suất 41.1%) → s ≈ 0.205
- Phần không song song được là gì:Phần không song song được (s ≈ 0.15–0.21) chủ yếu là chi phí khởi tạo process theo spawn trên Windows (import lại module ở mỗi worker) và tuần tự hóa/truyền tham số-kết quả qua IPC (ProcessPoolExecutor).

## 3. Sharding (`lab/s2/shard.py`)
- Hai lỗi ban đầu và kết quả sau khi sửa:
(1) dùng shard_key chỉ lấy prefix kho khiến tải dồn về kho lớn;
(2) dùng hash() có salt ngẫu nhiên theo từng process (PYTHONHASHSEED) nên worker này bỏ sót hoặc xử lý trùng với worker khác.
Cách sửa (parcel_id đầy đủ + hashlib.blake2b) và kết quả: 6000/6000 kiện xử lý đúng 1 lần, 0 trùng, 0 mất, per_worker = 1495 / 1526 / 1502 / 1477, imbalance = 1.017× (≤ 1.25).
## 4. So sánh Autoscaler: `policy_cpu` vs `policy_queue`
- Bảng số liệu (`p95_wait_s`, `worker_seconds`, `cost`):
policy_cpu (p95_wait_s = 164s, slo_violation_rate = 94.56%, worker_seconds = 248.0, late_task_seconds = 160568.0, cost = 32361.6, scale_changes = 0) vs policy_queue (p95_wait_s = 1s, slo_violation_rate = 0.0%, worker_seconds = 525.0, late_task_seconds = 0.0, cost = 525.0, scale_changes = 5).
- Vì sao `policy_cpu` không scale trên tải IO-bound: tải IO-bound khiến CPU worker tối đa chỉ 15%, luôn thấp hơn target 60% của HPA nên giữ nguyên 1 worker.
- Đánh đổi của `policy_queue` (cold start, stabilization window):trả worker_seconds = 525 (gấp ~2.1× so với 248) để đổi lấy p95_wait_s = 1.0s (thay vì 164s) và 0% vi phạm SLO; dùng cooldown/stabilization window tránh scale-down vội gây tốn lại cold start.