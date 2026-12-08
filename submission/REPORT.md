# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: `cá nhân` · Máy: laptop Intel Core i5-12500H, RAM 16 GB, NVIDIA RTX 3050 Laptop 4 GB VRAM, Windows 11 · Engine + phiên bản: llama.cpp build 13043 (commit 6606b17dd), bản Vulkan cho Windows cài qua winget
Model: Qwen3-0.6B (tier `smoke`): BF16 GGUF từ `unsloth/Qwen3-0.6B-GGUF`, Q8_0 và Q4_K_M tự tạo bằng `llama-quantize` (không imatrix) · Ngày đo: 08/12/2026

Vì sao không dùng Qwen3-8B của đề: Qwen3-8B Q4_K_M nặng 5 GB, không vừa 4 GB VRAM; chạy lệch sang CPU thì số đo phản ánh băng thông PCIe/RAM chứ không phải GPU. Chỉ dùng GPU rời: `GGML_VK_VISIBLE_DEVICES=0`, log xác nhận `offloaded 29/29 layers to GPU` trên Vulkan0 (RTX 3050), không chia sang iGPU Intel.

## Khuyến nghị

Dùng **llama.cpp (build 13043, Vulkan) với Qwen3-0.6B-Q8_0, `-np 1`**, flash attention bật nhưng tắt cooperative matrix (`GGML_VK_DISABLE_COOPMAT=1`), vì flash attention mặc định cho output sai trên RTX 3050 (mục 3). Tại knee **3,4 req/s** (offered), p95 TTFT 1,05 s và ITL p50 8 ms, trong SLO; goodput đạt 2,78 req/s ở knee, tối đa 2,92 req/s. Q8_0 **qua gate** (KLD 0,0008, same-top 97,6 %, 23/30 task tiếng Việt so với 22/30 của BF16); Q4_K_M nhanh hơn 14 % ở decode nhưng **trượt** gate nên không dùng.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0.gguf (qua gate) | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 3,4 (goodput 2,78 req/s tại knee) | `results/sweep.json` |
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

Qwen3-0.6B-Q4_K_M, 20 lượt mỗi biến thể (+1 lượt warm-up không tính), `-np 1 -c 8192`, `n_predict 8`, temperature 0, **flash attention tắt** (xem mục "Sự cố flash attention" bên dưới). Số từ `results/prompt_order.json`.

| Biến thể | TTFT trung vị | TTFT mean ± sd (min–max) | prompt_n trung vị | cache_n trung vị |
|---|---|---|---|---|
| A · reuse 0 | 47 ms | 61 ± 62 ms (41–325) | 42 | 2.990 |
| B · reuse 0 | 964 ms | 970 ± 32 ms (929–1.047) | 3.018 | 14 |
| B · reuse 256 | 922 ms | 929 ± 25 ms (899–994) | 3.018 | 14 |

**So với dự đoán: khớp về cơ chế, TTFT tuyệt đối của B cao hơn dự đoán ("vài trăm ms" → gần 1 giây).**
- A dùng lại gần hết prompt: `cache_n` 2.989–2.992 mỗi lượt, chỉ tính lại 35–51 token (giờ đổi + câu hỏi). TTFT trung vị 47 ms.
- B mất cache: `cache_n` chỉ 13–16 token, đúng đoạn `<|im_start|>system\nThời điểm hiện tại: …` trước chữ số giờ bị đổi; mỗi lượt prefill lại ~3.018 token. TTFT trung vị 964 ms, **gấp ~20 lần A**. Cùng token, chỉ khác thứ tự.
- `--cache-reuse 256` **không cứu được B** trên build 13043: `cache_n` giống hệt B · reuse 0 (13–16) ở mọi lượt, `prompt_ms` trung vị 758 vs 755 ms. TTFT trung vị thấp hơn 42 ms là dao động giữa hai lần khởi động server (≈ 1,5 sd), không phải nhờ cache.

Tốc độ prefill suy ra từ `prompt_ms` của B: ~4.000 token/s ở prompt 3k token (thấp hơn pp512 ~6.900 t/s ở task 3, vì chi phí attention tăng theo độ dài context).

Ngoại lệ: lượt đầu tiên được tính của A mất 325 ms dù `cache_n` = 2.992 và chỉ tính 40 token. Cache vẫn trúng, nên đây là chi phí một lần của engine (nhiều khả năng Vulkan dựng pipeline cho kích thước batch nhỏ lần đầu, vì warm-up là một lượt prefill 3k token). Vì vậy so sánh bằng trung vị.

**Thí nghiệm phụ `--trim-demo`: `--cache-reuse` dùng để làm gì.** Prompt cũ có một ghi chú ca trước ở đầu; prompt mới là đúng prompt đó bỏ ghi chú đi (giống cắt bớt lịch sử).

| reuse | request | TTFT | prompt_n | cache_n |
|---|---|---|---|---|
| 0 | cũ: có ghi chú | 2.333 ms (lượt lạnh đầu tiên của server) | 3.052 | 0 |
| 0 | mới: bỏ ghi chú | 953 ms | 3.000 | 3 |
| 256 | cũ: có ghi chú | 786 ms | 3.052 | 0 |
| 256 | mới: bỏ ghi chú | 264 ms | **1** | **3.002** |

Khi prompt mới chỉ *bỏ bớt* một đoạn so với cache, `--cache-reuse 256` dịch KV của phần còn lại và dùng lại 3.002 token, chỉ tính 1 token. Còn ở B, *token mới* (giờ đã đổi) chen vào trước khối cố định nên không khớp được, đúng như README giải thích về vòng reuse trong `server-context.cpp`. Ở dòng cuối TTFT vẫn 264 ms dù `prompt_ms` chỉ 49 ms: phần chênh nằm ngoài pha prompt (có thể là bước dịch KV); chỉ một mẫu nên không kết luận thêm.

**Hệ quả cho Trợ lý Vận hành:** đặt khối cố định (system + luật + tool) ở đầu, phần thay đổi (giờ, câu hỏi) ở cuối. Thay đổi miễn phí, giảm TTFT ~20 lần trên máy này; không cờ server nào bù lại được bố cục sai.

Lần chạy đầu (flash attention bật, cho ra output sai, đã bỏ) cũng cho cùng `cache_n`/`prompt_n` và cùng thứ tự A ≪ B ≈ B·reuse 256 (38 / 601 / 553 ms); chỉ số tuyệt đối khác vì kernel khác.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` và commit trước khi đo): **mean KLD ≤ 0,05 · same-top ≥ 90 % · điểm tiếng Việt tụt ≤ 3,4 điểm so với BF16**. Lý do: Trợ lý Vận hành trả lời bằng số cụ thể (biển số, giờ, khối lượng) nên bản quant phải gần như không lệch phân phối so với 16 bit; với 30 task mỗi câu là 3,3 điểm, nên chỉ chấp nhận sai thêm tối đa 1 câu, sai thêm từ 2 câu là mất chất lượng thật chứ không còn là nhiễu.

Dự đoán trước khi đo: Q4_K_M và Q8_0 decode nhanh hơn BF16 (decode bị giới hạn bởi băng thông bộ nhớ, file nhỏ hơn thì đọc ít byte hơn mỗi token), còn prefill (pp512) gần như không nhanh hơn vì bị giới hạn bởi tính toán. Q8_0 qua gate dễ dàng; Q4_K_M trên model chỉ 0,6B có nguy cơ trượt cửa 1, vì model nhỏ ít tham số dư nên lượng tử 4 bit làm lệch nhiều hơn model 8B.

### Kết quả

`llama-bench -p 512 -n 128 -r 5 -fa 0` · KLD: `llama-perplexity --kl-divergence`, 8 chunk × 512 token trên `data/logix/kld_text.txt`, base logits **tự tính từ Qwen3-0.6B-BF16.gguf** (không có file GV; với 0,6B máy tính được) · 30 task tiếng Việt, greedy, so với BF16. Số từ `results/quant.json`.

| Bản | GiB | tg128 t/s (mean ± sd, 5 lần) | pp512 t/s | mean KLD | KLD p99 | same-top % | PPL / base | VN đúng | Gate |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B-BF16 | 1,12 | 114,6 ± 0,3 | 3.168 ± 223 | 0 (base) | 0,00004 | 100,0 | 1,000 | 22/30 | QUA (tham chiếu) |
| Qwen3-0.6B-Q8_0 | 0,60 | **174,8 ± 3,0** | 7.074 ± 241 | **0,0008** | 0,006 | **97,6** | 1,000 | **23/30** | **QUA** |
| Qwen3-0.6B-Q4_K_M | 0,37 | 198,8 ± 3,7 | 6.860 ± 420 | 0,0575 | 0,497 | 86,0 | 1,041 | 16/30 | **TRƯỢT** cả cửa 1 và cửa 3 |

**Gate.** Q8_0 qua cả hai cửa với khoảng cách lớn: KLD 0,0008 (ngưỡng 0,05), 97,6 % token đầu trùng (ngưỡng 90 %), đúng 23/30, hơn BF16 1 câu (trong biên nhiễu 1 câu). Q4_K_M trượt mọi ngưỡng: KLD 0,0575 > 0,05, same-top 86,0 % < 90 %, và sai thêm 6 câu (tụt 20 điểm, ngưỡng 3,4). Đúng dự đoán: ở 0,6B, 4 bit làm lệch rõ rệt. Cửa 2 (needle context dài) không chạy, vì là phần tuỳ chọn.

**Quant tăng tốc pha nào.**
- *Decode:* có. Q8_0 nhanh hơn BF16 53 %, Q4_K_M nhanh hơn 73 %. Nhưng từ Q8_0 xuống Q4_K_M, file nhỏ đi 1,6 lần mà decode chỉ nhanh thêm 14 %. Với model 0,6B, mỗi token chỉ đọc ~0,4–0,6 GB, nên chi phí cố định mỗi bước (khởi chạy kernel, phần không phụ thuộc trọng số) chiếm phần đáng kể, không còn thuần giới hạn băng thông.
- *Prefill:* giữa hai bản quant thì không: Q4_K_M (6.860) còn chậm hơn Q8_0 (7.074), trong biên sd, đúng như README. Nhưng **trái dự đoán**, BF16 prefill chậm hơn hẳn (3.168, chỉ ~45 % Q8_0). Nhiều khả năng backend Vulkan trên máy này không có đường matmul BF16 nhanh như với Q8_0; chúng tôi không kiểm chứng thêm. Nên kết luận "quant không tăng tốc prefill" ở đây chỉ đúng khi so các bản đã lượng tử với nhau.

### Sự cố flash attention (phát hiện trong task 3, đã sửa, mọi số trên là sau khi sửa)

Lần chạy đầu cho số vô lý: BF16 chỉ đúng 1/30 task, Q8_0 có KLD 0,10, PPL base 120 (GV đo cùng model, cùng văn bản: 5,97). Output BF16 chép sai cả số có sẵn trong đề ("112 kg" thay vì "364 kg"). Thử trên 2 chunk với Q8_0:

| Cấu hình | PPL |
|---|---|
| Vulkan RTX 3050, mặc định (flash attention auto → bật) | 261,5 |
| `-ngl 0` (trọng số trên CPU, attention vẫn trên GPU) | 261,5 |
| Vulkan RTX 3050, `-fa off` | 13,88 |
| Vulkan RTX 3050, `GGML_VK_DISABLE_COOPMAT=1` | 13,84 |
| Vulkan iGPU Intel | 13,85 |

Kết luận: kernel flash attention dùng cooperative matrix của Vulkan cho kết quả sai trên RTX 3050 ở build 13043. Từ đó mọi lệnh chạy với `LLAMA_ARG_FLASH_ATTN=off` (llama-server, llama-perplexity) và `llama-bench -fa 0` (đã thêm tuỳ chọn `--bench-args` vào `steps/3_quant.py`). Biến môi trường được ghi vào trường `env` của mỗi file kết quả (thêm vào `steps/_common.py`). Sau khi sửa: PPL BF16 trên 8 chunk = 5,89 ± 0,30, điểm VN 22/23/16 khớp số GV (22/23/16 trên M4). Task 2 đã chạy lại với cấu hình này. Task 1 không cần chạy lại: kích thước KV cấp phát không phụ thuộc kernel attention.

Bài học: số tốc độ đẹp chưa chắc là số đúng; phải có một kiểm tra chất lượng (PPL, task thật) đi cùng mỗi cấu hình engine.

![Quant ladder](../results/quant.svg)

## 4 · Knee

**SLO (ghi trước khi chạy sweep):** TTFT p95 ≤ 2 s, ITL ≤ 100 ms. Lý do: điều phối viên/tài xế chờ chữ đầu tiên không quá 2 giây thì vẫn thấy hệ thống "đang trả lời"; 100 ms/token ≈ 10 token/s, nhanh hơn tốc độ đọc.

**Dự đoán:** với model 0,6B nằm gọn trong GPU, mỗi bước decode rẻ nên gom nhiều request vào một bước (thêm slot) sẽ tăng throughput; dự đoán `-np 4` cho knee cao nhất, `-np 1` thấp nhất, và ITL tăng khi thêm slot nhưng vẫn dưới 100 ms.

### Kết quả

Qwen3-0.6B-Q8_0 (bản qua gate), open-loop Poisson, 20 request mỗi mức, cùng seed 22 cho mọi mức, prompt ~3k token chung prefix + câu hỏi khác nhau, `n_predict 32` với `ignore_eos`, `-c = 4096 × -np`, warm-up mọi slot trước khi đo. Knee = rate cao nhất còn p95 TTFT ≤ 2 s *và* hàng chờ không dài ra (dừng ở mức trượt đầu tiên). Mọi request đều trúng prefix cache (`cache_n` ≈ 2.990).

**Cấu hình khuyến nghị: flash attention bật + `GGML_VK_DISABLE_COOPMAT=1`** (`results/sweep.json`):

| -np | rate (req/s) → p95 TTFT (s) | knee | goodput max | ITL p50 |
|---|---|---|---|---|
| 1 | 1,7 → 0,55 · 2,55 → 0,74 · **3,4 → 1,05** · 4,25 → 1,75 ⚠ · 5,1 → 2,15 ⚠ | **3,4** | **2,92** | 8–9 ms |
| 2 | 1,7 → 1,32 · 2,55 → 1,10 · **3,4 → 1,51** · 4,25 → 2,37 ⚠ · 5,1 → 3,93 ⚠ | 3,4 | 2,53 | 12–15 ms |
| 4 | 1,7 → 0,61 · **2,55 → 1,79** · 3,4 → 3,22 ⚠ · 4,25 → 4,18 ⚠ | 2,55 | 2,00 | 21–36 ms |

⚠ = hàng chờ đang dài ra (server xong ít hơn 90 % số request được gửi): không tính là knee dù p95 còn dưới SLO (như -np 1 ở 4,25 req/s).

**Cấu hình thay thế: flash attention tắt** (`results/sweep_fa_off.json`, chạy trước):

| -np | knee | goodput max | ITL p50 |
|---|---|---|---|
| 1 | 3,626 | 2,44 | 10 ms |
| 2 | – (mức thấp nhất 1,45 req/s đã p95 2,11 s) | 1,39 | 25–28 ms |
| 4 | 1,451 | 1,28 | 51–63 ms |
| 8 | – | 0,16 | 144–176 ms |

**So với dự đoán: sai.** Chúng tôi đoán `-np 4` thắng; thực tế **`-np 1` tốt nhất ở cả hai cấu hình**, thêm slot chỉ làm mỗi bước decode chậm đi mà không xong thêm request nào mỗi giây:
- Giá của việc thêm slot là ITL: FA bật + no-coopmat 8 → 12 → 21–36 ms; FA tắt 10 → 25 → 52 ms. Đo riêng 4 request đồng thời (FA tắt): ITL 52 ms, gần gấp 5 lần một request, nên gom batch không có lợi về throughput. Với FA bật + no-coopmat chỉ 27,7 ms (gấp ~3,3 lần), vì vậy cấu hình này mở rộng tốt hơn, nhưng vẫn chưa đủ để thắng `-np 1`.
- Knee của `-np 1` (3,626) ở bản FA tắt cao hơn con số 3,4 của bản khuyến nghị chỉ vì lưới rate khác nhau (rate tự chọn theo thời gian phục vụ một request); goodput tối đa (2,44 so với 2,92 req/s) và ITL (10 so với 8 ms) cho thấy bản FA bật + no-coopmat tốt hơn thật. Knee offered 3,4–3,6 req/s cao hơn throughput bền vững (~2,9 req/s) vì 20 request mỗi mức là ngắn; nên lấy ~2,9 req/s làm sức chứa khi lập kế hoạch.
- `-np 8` (FA tắt): KV 8 × 448 MiB = 3,5 GiB không vừa 4 GB VRAM, llama.cpp tự hạ xuống **14/29 layer trên GPU** (log `-v`), nửa model chạy CPU, nên sụp. Đây là trần cứng của máy này, đúng như công thức ở mục 1 dự báo. Không chạy lại `-np 8` với cấu hình khuyến nghị vì cùng lý do bộ nhớ.

Thứ tự này khác máy GV (M4: `-np 2` thắng). Trên RTX 3050 qua Vulkan, decode một chuỗi của model 0,6B đã rất nhanh (8 ms/token) và kernel batch nhiều chuỗi không hiệu quả bằng, nên thêm slot không đáng.

![Knee](../results/sweep.svg)

## Giới hạn

- **Model nhỏ hơn đề:** Qwen3-0.6B thay vì 8B (4 GB VRAM). Knee, tốc độ và mức lệch do quant đều không chuyển sang 8B được; ở 8B, Q4_K_M thường lệch ít hơn nhiều so với 0,6B.
- **Bug engine:** flash attention mặc định của Vulkan cho kết quả sai trên RTX 3050 ở build 13043. Cấu hình khuyến nghị dựa vào một biến môi trường (`GGML_VK_DISABLE_COOPMAT=1`) để né bug; bản llama.cpp hoặc driver khác có thể không cần, hoặc hành xử khác. Driver NVIDIA không được ghi lại.
- **Base logits tự tính** từ BF16 GGUF trên chính máy này (với FA tắt), không phải file GV; chỉ 8 chunk × 512 token văn bản synthetic. Nếu chính máy này tính BF16 lệch thì KLD bị lệch theo; PPL 5,89 khớp số GV 5,97 trong sai số nên rủi ro này thấp.
- **Cửa 3 chỉ có 30 câu:** mỗi câu 3,3 điểm. Q8_0 đúng 23 so với 22 của BF16: khác biệt nằm trong nhiễu, không có nghĩa Q8_0 tốt hơn. Cửa 2 (context dài) không chạy.
- **Sweep ngắn:** 20 request mỗi mức, mỗi cấu hình chạy một lần; p95 của 20 mẫu là giá trị thứ 19, nhạy với một request chậm. Knee là offered rate; throughput bền vững thấp hơn (~2,9 req/s).
- **Laptop, không phải server:** chạy bằng điện/pin, nhiệt độ và các app nền (trình duyệt, IDE) không được kiểm soát; tốc độ có thể dao động giữa các lần (thấy rõ ở pp512 sd ±220–420 t/s).
- **Hai lần chạy bị bỏ:** task 2 và task 3 lần đầu chạy với flash attention sai; số đã thay bằng lần chạy lại. Thứ tự A ≪ B ≈ B·reuse 256 không đổi giữa hai lần.
- **Đã sửa starter:** `servekit/server.py` (tắt server trên Windows), `steps/3_quant.py` (`--bench-args`), `steps/_common.py` (ghi biến môi trường vào kết quả). Không đổi cách đo.
