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
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | ghi trong REPORT mục 4 trước khi chạy sweep |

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

Qwen3-0.6B-Q4_K_M, 20 lượt mỗi biến thể (+1 lượt warm-up không tính), `-np 1 -c 8192`, `n_predict 8`, temperature 0. Số từ `results/prompt_order.json`.

| Biến thể | TTFT trung vị | TTFT mean ± sd (min–max) | prompt_n trung vị | cache_n trung vị |
|---|---|---|---|---|
| A · reuse 0 | 38 ms | 93 ± 237 ms (35–1100) | 42 | 2.990 |
| B · reuse 0 | 601 ms | 618 ± 51 ms (569–755) | 3.018 | 14 |
| B · reuse 256 | 553 ms | 573 ± 45 ms (537–685) | 3.018 | 14 |

**So với dự đoán: khớp cả ba dòng.**
- A dùng lại gần hết prompt: `cache_n` 2.989–2.992 mỗi lượt, chỉ tính lại 35–51 token (giờ đổi + câu hỏi). TTFT trung vị 38 ms.
- B mất cache: `cache_n` chỉ 13–16 token, đúng đoạn `<|im_start|>system\nThời điểm hiện tại: …` trước chữ số giờ bị đổi; mỗi lượt prefill lại ~3.018 token. TTFT trung vị 601 ms, **gấp ~16 lần A**. Cùng token, chỉ khác thứ tự.
- `--cache-reuse 256` **không cứu được B** trên build 13043: `cache_n` giống hệt B · reuse 0 (13–16) ở mọi lượt. TTFT trung vị thấp hơn 48 ms nhưng đó là dao động giữa hai lần khởi động server (chênh lệch ≈ 1 sd, `prompt_n`/`cache_n` y hệt, `prompt_ms` trung vị cùng là 432 ms), không phải nhờ cache.

Tốc độ prefill suy ra từ `prompt_ms` của B: ~7.000 token/s (3.018 token / 432 ms) trên RTX 3050 Vulkan.

Ngoại lệ: lượt đầu tiên được tính của A mất 1.100 ms dù `cache_n` = 2.992 và chỉ tính 40 token (`prompt_ms` 1.093). Cache vẫn trúng, nên đây là chi phí một lần của engine, nhiều khả năng Vulkan dựng pipeline cho kích thước batch nhỏ lần đầu (warm-up là một lượt prefill 3k token). Vì vậy dùng trung vị, không dùng mean, để so sánh.

**Thí nghiệm phụ `--trim-demo`: `--cache-reuse` dùng để làm gì.** Prompt cũ có một ghi chú ca trước ở đầu; prompt mới là đúng prompt đó bỏ ghi chú đi (giống cắt bớt lịch sử).

| reuse | request | TTFT | prompt_n | cache_n |
|---|---|---|---|---|
| 0 | cũ: có ghi chú | 3.416 ms (lượt lạnh đầu tiên của server) | 3.052 | 0 |
| 0 | mới: bỏ ghi chú | 835 ms | 3.000 | 3 |
| 256 | cũ: có ghi chú | 497 ms | 3.052 | 0 |
| 256 | mới: bỏ ghi chú | 370 ms | **1** | **3.002** |

Khi prompt mới chỉ *bỏ bớt* một đoạn so với cache, `--cache-reuse 256` dịch KV của phần còn lại và dùng lại 3.002 token, chỉ tính 1 token. Còn ở B, prompt có *token mới* (giờ đã đổi) chen vào trước khối cố định, nên không khớp được. Đúng như README giải thích về vòng reuse trong `server-context.cpp`. Ở dòng cuối TTFT vẫn 370 ms dù `prompt_ms` chỉ 75 ms: phần chênh nằm ngoài pha prompt (có thể là bước dịch KV hoặc dựng lại graph); chỉ có một mẫu nên không kết luận thêm.

**Hệ quả cho Trợ lý Vận hành:** đặt khối cố định (system + luật + tool) ở đầu, phần thay đổi (giờ, câu hỏi) ở cuối. Đây là thay đổi miễn phí, giảm TTFT ~16 lần trên máy này; không cờ server nào bù lại được bố cục sai.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` và commit trước khi đo): **mean KLD ≤ 0,05 · same-top ≥ 90 % · điểm tiếng Việt tụt ≤ 3,4 điểm so với BF16**. Lý do: Trợ lý Vận hành trả lời bằng số cụ thể (biển số, giờ, khối lượng) nên bản quant phải gần như không lệch phân phối so với 16 bit; với 30 task mỗi câu là 3,3 điểm, nên chỉ chấp nhận sai thêm tối đa 1 câu, sai thêm từ 2 câu là mất chất lượng thật chứ không còn là nhiễu.

Dự đoán trước khi đo: Q4_K_M và Q8_0 decode nhanh hơn BF16 (decode bị giới hạn bởi băng thông bộ nhớ, file nhỏ hơn thì đọc ít byte hơn mỗi token), còn prefill (pp512) gần như không nhanh hơn vì bị giới hạn bởi tính toán. Q8_0 qua gate dễ dàng; Q4_K_M trên model chỉ 0,6B có nguy cơ trượt cửa 1, vì model nhỏ ít tham số dư nên lượng tử 4 bit làm lệch nhiều hơn model 8B.

[điền: bảng kích thước, tg t/s ± độ lệch, pp t/s, mean KLD, same-top %, điểm tiếng Việt, qua/trượt gate. Quant tăng tốc pha nào, không tăng tốc pha nào?]

![Quant ladder](../results/quant.svg)

## 4 · Knee

**SLO (ghi trước khi chạy sweep):** TTFT p95 ≤ 2 s, ITL ≤ 100 ms. Lý do: điều phối viên/tài xế chờ chữ đầu tiên không quá 2 giây thì vẫn thấy hệ thống "đang trả lời"; 100 ms/token ≈ 10 token/s, nhanh hơn tốc độ đọc.

**Dự đoán:** với model 0,6B nằm gọn trong GPU, mỗi bước decode rẻ nên gom nhiều request vào một bước (thêm slot) sẽ tăng throughput; dự đoán `-np 4` cho knee cao nhất, `-np 1` thấp nhất, và ITL tăng khi thêm slot nhưng vẫn dưới 100 ms.

### Kết quả

[điền sau khi đo: p95 TTFT theo rate cho từng -np, knee của từng đường, đổi lại ITL thế nào khi thêm slot.]

![Knee](../results/sweep.svg)

## Giới hạn

[điền: điều gì có thể làm số của bạn sai hoặc không áp dụng được ở nơi khác: máy đang chạy app khác, số lần lặp, model nhỏ hơn đề, tập văn bản KLD nhỏ, task tiếng Việt chỉ 30 câu…]
