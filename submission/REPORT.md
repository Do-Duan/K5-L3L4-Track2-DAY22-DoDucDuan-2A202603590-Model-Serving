# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: `cá nhân` · Máy: laptop Intel Core i5-12500H, RAM 16 GB, NVIDIA RTX 3050 Laptop 4 GB VRAM, Windows 11 · Engine + phiên bản: llama.cpp build 13043 (commit 6606b17dd), bản Vulkan cho Windows cài qua winget
Model: Qwen3-0.6B (tier `smoke`): BF16 GGUF từ `unsloth/Qwen3-0.6B-GGUF`, Q8_0 và Q4_K_M tự tạo bằng `llama-quantize` (không imatrix) · Ngày đo: 08/12/2026

Vì sao không dùng Qwen3-8B của đề: Qwen3-8B Q4_K_M nặng 5 GB, không vừa 4 GB VRAM; chạy lệch sang CPU thì số đo phản ánh băng thông PCIe/RAM chứ không phải GPU. Chỉ dùng GPU rời: `GGML_VK_VISIBLE_DEVICES=0`, log xác nhận `offloaded 29/29 layers to GPU` trên Vulkan0 (RTX 3050), không chia sang iGPU Intel.

## Khuyến nghị

[điền 2–3 câu: dùng engine nào, bản quant nào, mấy slot (-np); throughput hoặc goodput tại knee dưới SLO; bản đó qua gate hay không.]

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | [điền tên file] | `results/quant.json` |
| Số slot (-np) | [điền] | `results/sweep.json` |
| Knee dưới SLO (req/s) | [điền] | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ [điền] s · ITL ≤ [điền] ms | |

## 1 · KV calculator

Công thức (Qwen3 là full attention + GQA, không MLA, không sliding window):
`bytes/token = 2 (K và V) × num_hidden_layers × num_key_value_heads × head_dim × bytes/phần tử`

| config | layers | kv_heads | head_dim | B/token (f16) | MiB @ -c 4096 |
|---|---|---|---|---|---|
| Qwen3-0.6B | 28 | 8 | 128 | 114.688 | 448 |
| Qwen3-1.7B | 28 | 8 | 128 | 114.688 | 448 |
| Qwen3-4B | 36 | 8 | 128 | 147.456 | 576 |
| Qwen3-8B | 36 | 8 | 128 | 147.456 | 576 |
| Qwen3-14B | 40 | 8 | 128 | 163.840 | 640 |

Đối chiếu với llama-server (`-c 4096 -np 1 -v`, model Qwen3-0.6B-Q4_K_M; log ở `results/logs/kv-*.log`):

| KV cache | Tính | llama-server báo | Lệch |
|---|---|---|---|
| f16 | 448,00 MiB | 448,00 MiB | +0,00 % |
| q8_0 (`-ctk q8_0 -ctv q8_0 -fa on`) | 238,00 MiB | 238,00 MiB | +0,00 % |

Khớp tuyệt đối vì llama.cpp cấp phát đúng `n_ctx` cell cho mỗi layer, không đệm thêm. q8_0 là 238 chứ không phải 224 MiB (một nửa f16): mỗi khối 32 giá trị lưu 32 byte dữ liệu + 2 byte scale f16, tức 1,0625 byte/phần tử, 448 × 34/64 = 238. KV không phụ thuộc bản quant của trọng số (Q4_K_M hay Q8_0 cho cùng số), chỉ phụ thuộc kiến trúc, `-c` và kiểu cache. Cũng như README mô tả, dòng `llama_kv_cache: size = …` in hai lần: lần đầu `KV buffer size = 0.00 MiB` là lượt thử "fit".

Lưu ý khi chạy trên Windows: starter tắt server bằng `SIGINT`, Windows không hỗ trợ nên lần chạy đầu crash. Đã sửa `servekit/server.py` dùng `proc.terminate()` khi `os.name == "nt"`; macOS/Linux giữ nguyên.

## 2 · Thứ tự prompt

### Dự đoán (ghi ngày 08/12/2026, trước khi chạy `steps/2_prompt_order.py`)

Prompt mỗi lượt ≈ 3.000 token. Giờ tăng 37 giây mỗi lượt, câu hỏi đổi mỗi lượt. Prefix cache của llama.cpp chỉ dùng lại phần **đầu** prompt trùng với lượt trước.

| Biến thể | cache_n dự đoán | prompt_n dự đoán | TTFT trung vị dự đoán |
|---|---|---|---|
| A · reuse 0 | ≈ 2.950 (cả khối system + tools, cộng phần giờ còn trùng) | vài chục token (giờ đổi + câu hỏi) | thấp nhất, cỡ vài chục ms |
| B · reuse 0 | chỉ khoảng 10 token (`<\|im_start\|>system\nThời điểm hiện tại: 08:4…` trước chữ số giờ bị đổi) | ≈ 3.000, gần như prefill lạnh mọi lượt | cao hơn A cỡ 10 lần trở lên, dự đoán vài trăm ms trên RTX 3050 |
| B · reuse 256 | như B · reuse 0 | như B · reuse 0 | như B · reuse 0 |

Lý do cho dòng cuối: README cho biết với llama.cpp b12977, vòng reuse chỉ bỏ qua token thừa trong *cache*, không bỏ qua token mới trong *prompt*, nên vài token giờ đã đổi ở đầu chặn mọi khớp phía sau. Máy này chạy build 13043, mới hơn; chúng tôi dự đoán logic này không đổi, nhưng đây là điều cần đo chứ không mặc nhiên đúng. Nếu B · reuse 256 cho `cache_n` lớn thì nghĩa là bản mới đã đổi hành vi.

Độ chắc của dự đoán: thứ tự A ≪ B ≈ B·reuse 256 thì khá chắc; con số TTFT tuyệt đối thì không chắc vì chưa đo tốc độ prefill của 0.6B trên Vulkan/RTX 3050 (task 3 sẽ đo pp512).

### Kết quả

[điền sau khi đo: TTFT trung vị, prompt_n và cache_n trung vị của A, B (reuse 0), B (reuse 256). Kết quả khớp hay khác dự đoán, vì sao.]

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
