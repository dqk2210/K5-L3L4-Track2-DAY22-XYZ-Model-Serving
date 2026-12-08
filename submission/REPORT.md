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
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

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

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo, lúc `17:27:34` trước thời điểm đo `17:49:04`): `max_mean_kld ≤ 0,10`, `min_same_top_pct ≥ 85 %`, `max_vi_drop_pts ≤ 5` điểm %. Lý do: giữ phân phối đầu ra sát bản gốc (KLD thấp, trùng token đầu cao) và không để độ chính xác tiếng Việt trên 30 task LogiX tụt quá 5 điểm %.

Kết quả đo (5 lần lặp `llama-bench`, 8 chunk × 512 token với `kld_base = Qwen3-8B-Q8_0.kld`, 30 task tiếng Việt greedy):

| Model | GiB | tg128 (t/s ± std) | pp512 (t/s ± std) | Mean KLD | Same-top (%) | VN (/30) | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-8B-Q4_K_M.gguf` | 4,68 | 52,1 ± 1,5 | 1857 ± 38 | 0,0132 | 90,4 % | 24/30 (80,0 %) | **QUA** |
| `Qwen3-8B-Q8_0.gguf` | 8,11 | 2,12 ± 0,03 | 109 ± 2 | 0,0000 | 100,0 % | 24/30 (80,0 %) | **QUA** (ref) |

- **Đánh giá gate:** `Qwen3-8B-Q4_K_M` **QUA** cả cửa 1 (`mean_kld = 0,0132 ≤ 0,10`, `same_top = 90,4 % ≥ 85 %`, `PPL ratio = 1,0124`) lẫn cửa 3 (`24/30 = 80,0 %`, tụt `0,0` điểm % so với bản tham chiếu `Q8_0`; cả hai bản sai cùng 6 câu `vi15, vi17, vi19, vi27, vi28, vi29`). *(Lưu ý: `kld_base` trong lần đo này là logits của `Qwen3-8B-Q8_0`, nên KLD của `Q4_K_M` phản ánh độ lệch của 4-bit so với 8-bit).*
- **Quant tăng tốc pha nào, không tăng tốc pha nào?** Về nguyên lý trên cùng một thiết bị (khi cả hai bản đều nằm trọn trong VRAM), quant hóa **tăng tốc pha decode (`tg128`)** vì decode bị nghẽn băng thông bộ nhớ (mỗi token sinh ra phải đọc lại toàn bộ trọng số, giảm từ 8,11 GiB xuống 4,68 GiB giảm ~42 % lượng đọc), và **không tăng tốc pha prefill (`pp512`)** vì prefill bị nghẽn tính toán (compute-bound, thậm chí 4-bit còn tốn thêm chi phí giải nén dequantize). Trên số đo thực tế của máy nhóm (RTX 3060 6 GB VRAM), hiệu ứng này còn bị khuếch đại bởi **ngưỡng VRAM**: `Q4_K_M` (4,68 GiB) nằm trọn trong 6 GB VRAM nên đạt `tg128 = 52,1 t/s` và `pp512 = 1857 t/s`, trong khi `Q8_0` (8,11 GiB) vượt VRAM và tràn sang RAM/CPU nên cả `tg128` lẫn `pp512` đều sụt mạnh xuống `2,12 t/s` (chậm hơn ~24,6 lần) và `109 t/s` (chậm hơn ~17,1 lần). Vì vậy trên cấu hình 6 GB VRAM, `Qwen3-8B-Q4_K_M` là lựa chọn duy nhất khả thi để chuyển sang Task 4.

![Quant ladder](../results/quant.svg)

## 4 · Knee

[điền: p95 TTFT theo rate cho từng -np, knee của từng đường, đổi lại ITL thế nào khi thêm slot.]

![Knee](../results/sweep.svg)

## Giới hạn

[điền: điều gì có thể làm số của bạn sai hoặc không áp dụng được ở nơi khác: máy đang chạy app khác, số lần lặp, model nhỏ hơn đề, tập văn bản KLD nhỏ, task tiếng Việt chỉ 30 câu…]
