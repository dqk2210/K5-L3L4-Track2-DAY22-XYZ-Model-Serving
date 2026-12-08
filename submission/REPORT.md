# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Nhóm 3 người (A, B, C) · Máy: ASUS TUF Gaming F15 (Intel Core i7-11600H, 16 GB RAM, NVIDIA RTX 3060 Laptop 6 GB VRAM) · Engine + phiên bản: llama.cpp b12977 (CUDA 12.4, `LLAMA_ARG_N_GPU_LAYERS=20`)
Model: Qwen3-8B · Ngày đo: 08/12/2026

## Khuyến nghị

[điền 2–3 câu: dùng engine nào, bản quant nào, mấy slot (-np); throughput hoặc goodput tại knee dưới SLO; bản đó qua gate hay không.]

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | [điền tên file] | `results/quant.json` |
| Số slot (-np) | [điền] | `results/sweep.json` |
| Knee dưới SLO (req/s) | [điền] | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ [điền] s · ITL ≤ [điền] ms | |

## 1 · KV calculator

Công thức cho attention chuẩn (GQA): `bytes/token = 2 (K và V) × layers × kv_heads × head_dim × bytes/element`. Từ `data/configs/`: `Qwen3-0.6B` và `Qwen3-1.7B` tốn **114.688 B/token** (`28 × 8 × 128`, 448,0 MiB @ `-c 4096`); `Qwen3-4B` và `Qwen3-8B` tốn **147.456 B/token** (`36 × 8 × 128`, 576,0 MiB @ `-c 4096`); `Qwen3-14B` tốn **163.840 B/token** (`40 × 8 × 128`, 640,0 MiB @ `-c 4096`).

Đối chiếu trực tiếp với `llama-server` (`Qwen3-8B-Q4_K_M.gguf`, `-c 4096`, `-np 1`):
- `f16` (2 B/element): tính **576,00 MiB**, server cấp phát **576,0 MiB** (CPU 272,00 MiB + CUDA0 304,00 MiB), lệch **+0,00 %**.
- `q8_0` (34/32 B/element): tính **306,00 MiB**, server cấp phát **306,0 MiB**, lệch **+0,00 %**.

Lệch 0 % vì Qwen3 sử dụng GQA chuẩn đồng nhất trên cả 36 layer, không có sliding window hay layer tuyến tính (hybrid/MLA).

## 2 · Thứ tự prompt

Dự đoán trước khi đo: B (đặt giờ lên đầu) sẽ chậm hơn A (khối cố định ở đầu) khoảng 10–30 lần do mất prefix cache mỗi lượt; kỳ vọng `--cache-reuse 256` sẽ tái sử dụng được phần khối system + 18 tool phía sau để kéo TTFT của B·reuse 256 xuống gần bằng A.

Kết quả đo (20 lượt mỗi biến thể, `-np 1`, `Qwen3-8B-Q4_K_M`):
- **A·reuse 0:** TTFT trung vị **422** ms · `cache_n` trung vị **2.990** · `prompt_n` trung vị **42** (chỉ tính lại phần giờ và câu hỏi mới).
- **B·reuse 0:** TTFT trung vị **4.787** ms · `cache_n` trung vị **14** · `prompt_n` trung vị **3.018** (chậm hơn A ~11,3 lần).
- **B·reuse 256:** TTFT trung vị **4.363** ms · `cache_n` trung vị **14** · `prompt_n` trung vị **3.018** (vẫn chậm hơn A ~10,3 lần).

Đối chiếu dự đoán: Đúng ở nửa đầu (B chậm hơn A ~11,3 lần, nằm trong khoảng 10–30 lần dự đoán), nhưng **sai ở nửa sau**: `--cache-reuse 256` **không** cứu được B (`cache_n` giữ nguyên ở 14 token). Lý do: `llama.cpp` chỉ bỏ qua token thừa trong cache khi cắt bớt tiền tố chứ không bỏ qua token mới thay đổi ở đầu prompt, nên một token giờ thay đổi ở đầu chặn toàn bộ phần khớp phía sau.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): [điền ba ngưỡng và một câu lý do]

[điền: bảng kích thước, tg t/s ± độ lệch, pp t/s, mean KLD, same-top %, điểm tiếng Việt, qua/trượt gate. Quant tăng tốc pha nào, không tăng tốc pha nào?]

![Quant ladder](../results/quant.svg)

## 4 · Knee

[điền: p95 TTFT theo rate cho từng -np, knee của từng đường, đổi lại ITL thế nào khi thêm slot.]

![Knee](../results/sweep.svg)

## Giới hạn

[điền: điều gì có thể làm số của bạn sai hoặc không áp dụng được ở nơi khác: máy đang chạy app khác, số lần lặp, model nhỏ hơn đề, tập văn bản KLD nhỏ, task tiếng Việt chỉ 30 câu…]
