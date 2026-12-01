# S2 · Phân tích thực nghiệm cụm worker

## 1. Dự đoán vs Số đo thực tế (`matrix`)
| Workload | Mode | Dự đoán | Đo thực tế | Chênh lệch & Giải thích |
|---|---|---:|---:|---|

## 2. Đường cong scaling & Định luật Amdahl (`W1`)
- Công thức: S(n) = 1 / (s + (1 - s)/n)
- Giá trị s ước tính từ n = 1, 2, 4, 8:
- Phần không song song được là gì:

## 3. Sharding (`lab/s2/shard.py`)
- Hai lỗi ban đầu và kết quả sau khi sửa:

## 4. So sánh Autoscaler: `policy_cpu` vs `policy_queue`
- Bảng số liệu (`p95_wait_s`, `worker_seconds`, `cost`):
- Vì sao `policy_cpu` không scale trên tải IO-bound:
- Đánh đổi của `policy_queue` (cold start, stabilization window):