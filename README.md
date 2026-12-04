# Qwen4-35B-A3B at 79–82 tok/s on 8 GB VRAM (32K–512K Context)

> **Running Alibaba's 35B MoE (`Qwen4-35B-A3B`, `UD-IQ4_XS` 4-bit dynamic quant) at 79–82 tok/s on code (86–88 tok/s warm peak) on an 8 GB VRAM Windows desktop — with Chrome open, 4–5+ GB free RAM, zero main-model degradation, and up to 512K context fully on GPU.**

[![Engine](https://img.shields.io/badge/Engine-llama.cpp%20b12977-blue)](https://github.com/ggml-org/llama.cpp)
[![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B%20UD--IQ4__XS-orange)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
[![Drafter](https://img.shields.io/badge/Speculative-DFlash2%20(Lossless)-brightgreen)](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF)
[![VRAM](https://img.shields.io/badge/VRAM-8%20GB%20RTX%205060%20Ti-76B900)](#1-verified-hardware--bandwidth-baseline)
[![Benchmarks](https://img.shields.io/badge/Verified%20Runs-56%20JSON%20Logs-purple)](benchmarks/results)

Out of the box on an 8 GB GPU + 32 GB RAM Windows PC, `Qwen4-35B-A3B` typically runs at **24–36 tok/s** (`24.5–27.4 tok/s` on NInfer-all, `36.0 tok/s` on stock `llama.cpp`). By stacking five targeted CPU/GPU/speculative-decoding optimizations — **without quantizing the main model further** — this guide pushes sustained generation speed by **+127% over stock `llama.cpp`** and **~3× over `NInfer-all`**.

---

## Headline Results (Windows 11, Chrome & Desktop Open)

All numbers below use the exact same **`unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`)** main weights (`temperature=0`, 512–600 decode tokens per prompt, warm GPU MoE cache):

| Profile | Context | GPU MoE Cache | Code (tok/s) | Prose (tok/s) | JSON (tok/s) | Avg (tok/s) | Peak `tg_3s` | VRAM / Free RAM | Validation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **32K Max Speed** (`DFlash2 Q8_0`) | 32,768 | 3450 MiB | **82.27** | **66.36** | **80.90** | **76.51** | **88.0** | 7.54 GB / 5.2 GB | — |
| **128K Daily Champion** (`DFlash2 Q4_0`) | 131,072 | 3100 MiB* | **79.06** | **52.86** | **74.75** | **68.89** | **86.0** | 7.72 GB / 4.7 GB | **4/4** coding/math PASS (**80.65 tok/s** thinking+code), **29K** NIAH PASS |
| **256K Long Context** (`DFlash2 Q4_0`) | 262,144 | 2150 MiB* | **72.24** | **51.75** | **69.71** | **64.57** | **75.0** | 7.71 GB / 4.2 GB | **29K** NIAH PASS |
| **512K Ultra Context** (`DFlash2 Q4_0`) | 524,288 | 400 MiB | **45.97** | **32.48** | **42.97** | **40.47** | **49.9** | 7.67 GB / 4.0 GB | **14.6K** NIAH PASS |

*\*Note: Launch scripts default to slightly more conservative `3000 MiB` (128K) and `2100 MiB` (256K) MoE cache budgets for extra Windows desktop/Chrome VRAM safety margin.*  
*\*Why Code/JSON is faster than Prose: `DFlash2` achieves ~48–50% draft acceptance on structured code/JSON vs ~25–33% on open-ended creative prose. Both are reported separately for full transparency.*

---

## Table of Contents

1. [Verified Hardware & Bandwidth Baseline](#1-verified-hardware--bandwidth-baseline)
2. [What Hardware Do You Need to Reproduce This?](#2-what-hardware-do-you-need-to-reproduce-this)
3. [Quick Start (Step-by-Step Windows Setup)](#3-quick-start-step-by-step-windows-setup)
4. [The 5 Engineering Breakthroughs (+127% Speedup)](#4-the-5-engineering-breakthroughs-127-speedup)
5. [Full Benchmark Progression & Head-to-Head Engine Comparison](#5-full-benchmark-progression--head-to-head-engine-comparison)
6. [December 2026 Inference Ecosystem Audit](#6-december-2026-inference-ecosystem-audit)
7. [Quantization Quality & Intelligence Analysis (`UD-IQ4_XS` vs Original BF16)](#7-quantization-quality--intelligence-analysis-ud-iq4_xs-vs-original-bf16)
8. [Coding, Reasoning & Long-Context Validation](#8-coding-reasoning--long-context-validation)
9. [Reproducing the Benchmarks](#9-reproducing-the-benchmarks)
10. [Extra Tuning Tips & Future Speedups](#10-extra-tuning-tips--future-speedups)

---

## 1. Verified Hardware & Bandwidth Baseline

Every number below was independently measured on the test machine prior to benchmarking (December 4, 2026):

| Component | Verified Spec / Measured Performance | Notes |
| --- | --- | --- |
| **OS** | Windows 11 Pro (`10.0.26300`, 64-bit) | Power plan set to **High Performance** (`8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c`) |
| **CPU** | Intel Core i7-12700F (8P + 4E, 12C / 20T) | L2 12 MiB, L3 25 MiB; AVX2 + AVX-VNNI (`ggml-cpu-alderlake.dll`) |
| **CPU Topology** | P-cores `[0,1]..[14,15]` (`0x5555` = 8P 1T/core; **`0x5554` = 7P leaving Core 0 free**); E-cores `[16..19]` | Mapped via Win32 `GetLogicalProcessorInformationEx` |
| **GPU** | NVIDIA GeForce RTX 5060 Ti 8GB (`sm_120`, 36 SMs) | `8151 MiB` GDDR7 (~7013 MiB free at idle), 180 W TDP |
| **Driver / CUDA** | Driver `610.88`, CUDA UMD `13.3` | Compatible with `llama.cpp b12977` CUDA 13.5 & `NInfer-all` CUDA 13.4 |
| **Measured VRAM BW** | **367.4 GB/s** (512 MB D2D copy) | 82% of 448 GB/s GDDR7 theoretical peak |
| **Measured PCIe BW** | **18.19 GB/s H2D** \| **15.43 GB/s D2H** \| **18.06 GB/s** (2 MB expert chunks) | Active PCIe Gen 5 x8 link |
| **System RAM** | 32 GB (2 × 16 GB) Team Group `UD5-5200` (Dual-Channel) | Running at JEDEC **4800 MT/s** during all benchmarks (XMP disabled) |
| **Measured RAM BW** | **51.60 GB/s** (8-thread copy) \| **28.77 GB/s** (1-thread copy) | Enabling XMP (`5200 MT/s`) adds +8.3% free RAM bandwidth (~+4–6 tok/s) |
| **Storage** | WD Blue SN5000 1TB NVMe SSD | Serves the 10.73 GiB `IQ4_NL` PLE/Engram n-gram shard lazily (`--lazy-mode auto`) |

---

## 2. What Hardware Do You Need to Reproduce This?

Because hybrid MoE inference splits work across GPU (attention + KV cache + hot experts + `DFlash2` draft) and CPU/RAM (routed expert misses + 5-token batch verification), here is how different hardware scales:

| Component | Recommended Minimum | How Other Hardware Compares |
| --- | --- | --- |
| **System RAM *(Primary Bottleneck)*** | **32 GB dual-channel DDR5** (~50+ GB/s) | **16 GB RAM:** cannot keep the ~15.5 GiB routed experts resident → NVMe thrashing (single-digit tok/s).<br>**32 GB DDR4 (~30–35 GB/s):** works cleanly, expect ~**45–55 tok/s** on code.<br>**DDR5-6000/6400 (~70–80 GB/s):** expect ~**95–105 tok/s** on code with the same 8 GB GPU. |
| **GPU** | **8 GB VRAM** (RTX 4060 / 4060 Ti / 5060 / 5060 Ti) | Fast VRAM keeps dense layers, KV cache, hot experts, and `DFlash2` fast. **12–16 GB GPUs** can raise `--moe-cache-mib` to 6000–10000+ MiB and easily exceed **100+ tok/s**. |
| **CPU** | **8+ P-cores** with **AVX-VNNI** (Intel 12th–14th Gen / Core Ultra) or **AVX-512** (AMD Ryzen 7000/9000) | Leave Core 0 free for Windows/CUDA. **Ryzen 7000/9000 (AVX-512)** + DDR5-6000 benefits even further from `CPU_REPACK` 5-token batch verification. |
| **Storage** | **NVMe SSD** (PCIe Gen 3/4) | Required for smooth lazy streaming of the 10.73 GiB PLE/Engram n-gram table; SATA SSDs or HDDs will stutter. |

---

## 3. Quick Start (Step-by-Step Windows Setup)

### Step 1: Download `llama.cpp` (`b12977+` CUDA Windows x64)
Download the Windows x64 CUDA release + `cudart` bundle from [`ggml-org/llama.cpp` Releases](https://github.com/ggml-org/llama.cpp/releases) (`b12977` or newer) and extract into `bin/llama/` inside your clone of this repo.

### Step 2: Download the Model & `DFlash2` Drafter
Place the downloaded `.gguf` files into `models/`:

1. **Main Model (`UD-IQ4_XS`, 2 shards, ~29.8 GiB total):** from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF):
   - `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (19.11 GiB — main weights & routed experts)
   - `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` (10.73 GiB — `IQ4_NL` PLE/Engram n-gram table, streamed lazily from NVMe)
2. **`DFlash2` Speculative Drafter (`Q8_0`, 411.2 MiB):** from [`foobarbif/Qwen4-35B-A3B-DFlash2-GGUF`](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF):
   - `dflash2-Qwen4-35B-A3B-Q8_0.gguf`

### Step 3: Losslessly Quantize *Only* the `DFlash2` Drafter (`Q8_0` → `Q4_0`)
For the **128K / 256K / 512K** profiles, shrinking only the external drafter from `411.2 MiB` → `222.8 MiB` frees ~190 MiB of VRAM for the GPU MoE cache with **0% impact on target model intelligence** (speculative decoding mathematically verifies every drafted token against the exact target model logits).

Run [`scripts/quantize_dflash2_q4_0.bat`](scripts/quantize_dflash2_q4_0.bat) (takes ~1.3 seconds):
```bat
bin\llama\llama-quantize.exe --allow-requantize ^
  models\dflash2-Qwen4-35B-A3B-Q8_0.gguf ^
  models\dflash2-Qwen4-35B-A3B-Q4_0.gguf Q4_0
```

### Step 4: Launch Your Profile
All scripts expose the **built-in Web UI** at `http://127.0.0.1:8080` and an **OpenAI-compatible API** at `http://127.0.0.1:8080/v1` (model alias `qwen4-35b-a3b`). You can override paths/threads via environment variables (`LLAMA_BIN`, `MODEL_PATH`, `DRAFT_PATH`, `CPU_THREADS`, `CPU_MASK`, `MOE_CACHE_MIB`) or edit the top of the `.bat` file.

| Launch Script | Context | MoE Cache | Best For | Code / Peak Speed |
| --- | ---: | ---: | --- | --- |
| [`scripts/start_qwen4_128k_daily.bat`](scripts/start_qwen4_128k_daily.bat) | **128K** | 3000 MiB | **Recommended Daily Driver** (coding agents, IDE, chat) | **79.1 / 86.0 tok/s** |
| [`scripts/start_qwen4_256k_longctx.bat`](scripts/start_qwen4_256k_longctx.bat) | **256K** | 2100 MiB | Multi-file repo analysis & long agent sessions | **72.2 / 75.0 tok/s** |
| [`scripts/start_qwen4_32k_maxspeed.bat`](scripts/start_qwen4_32k_maxspeed.bat) | **32K** | 3450 MiB | Maximum single-turn speed (`DFlash2 Q8_0`) | **82.3 / 88.0 tok/s** |
| [`scripts/start_qwen4_512k_ultra.bat`](scripts/start_qwen4_512k_ultra.bat) | **512K** | 400 MiB | Whole-codebase / huge document audits on 8 GB VRAM | **46.0 / 49.9 tok/s** |

### Raw Command (128K Daily Champion)
```bat
llama-server.exe ^
  -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf ^
  -md dflash2-Qwen4-35B-A3B-Q4_0.gguf ^
  -ngl 999 -ngld 999 -cmoe ^
  -ot "per_layer_token_embd|token_embd=CPU" ^
  --moe-cache-mib 3000 --moe-cache-cpu-share 0.94 ^
  -lm none --lazy-mode auto ^
  -fa on -ctk q4_0 -ctv q4_0 ^
  -ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch 16 ^
  -c 131072 -np 1 -b 2048 -ub 128 ^
  -t 7 --cpu-mask 0x5554 --cpu-strict 1 --poll 100 --prio 2 ^
  --spec-type draft-dflash2 --spec-draft-n-max 4 --spec-draft-p-min 0 ^
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 ^
  --jinja --fit off --alias qwen4-35b-a3b ^
  --host 127.0.0.1 --port 8080
```

---

## 4. The 5 Engineering Breakthroughs (+127% Speedup)

### 1. Freeing Core 0 for CUDA / WDDM (`-t 7 --cpu-mask 0x5554 --cpu-strict 1 --poll 100 --prio 2`) → **+11.2 tok/s**
With `--poll 100 --prio 2`, worker threads aggressively spin-wait for zero-latency dispatch. Pinning all 8 P-cores (`0x5555`) starves **Core 0**, where Windows WDDM and NVIDIA driver DPCs handle GPU submission interrupts. Dropping from 8 threads (`0x5555`) to **7 threads (`0x5554`, Cores 1–7)** immediately jumped average throughput from `55.7` → `66.6 tok/s` (`+11.2 tok/s` on code/JSON).

**How to choose `--cpu-mask` for your own CPU** (1 thread per physical P-core, skipping Core 0):
- **Intel 8P + E-cores (i7-12700 / 13700 / 14700, 12900 / 13900 / 14900):** `-t 7 --cpu-mask 0x5554`
- **Intel 6P + E-cores (i5-12600K / 13600K / 14600K):** `-t 5 --cpu-mask 0x0554`
- **AMD Ryzen 8-core (7700X / 7800X3D / 9700X / 9800X3D, SMT on):** `-t 7 --cpu-mask 0x5554`
- **AMD Ryzen 12-core / 16-core:** `-t 11 --cpu-mask 0x555554` or `-t 15 --cpu-mask 0x55555554` *(test `-t 7` to `-t 11` as dual-channel DDR5 saturates around 7–8 threads)*

### 2. `-lm none --lazy-mode auto` (`CPU_REPACK` AVX-VNNI) → **+5.5 tok/s decode, +54% prefill, -1.4 GB RAM**
With standard `mmap` (`-lm auto`), `llama.cpp` cannot repack CPU-resident `Q4_K`/`IQ4_XS` expert weights into optimal interleaved AVX-VNNI / AVX-512 SIMD layouts. Passing **`-lm none --lazy-mode auto`** enables `CPU_REPACK` for all RAM-resident routed experts while *still* lazily streaming Shard 2 (the `10.73 GiB` `IQ4_NL` PLE/Engram n-gram table) on-demand from NVMe.

### 3. `--moe-cache-cpu-share 0.94` (The Windows Hybrid Sweet Spot) → **+9.0 tok/s**
On Windows, pageable host expert weights cannot use zero-copy pinned DMA into VRAM without stalling:
- `--moe-cache-cpu-share 0.65` (default) triggers too many unpinned H2D stalls (`46.6 tok/s`).
- `--moe-cache-cpu-share 1.00` executes *every* cache miss on CPU, effectively freezing the GPU cache from ever promoting newly hot experts (`47.6 tok/s`).
- **`--moe-cache-cpu-share 0.94`** runs 94% of misses directly on DDR5-4800 CPU SIMD (~51.6 GB/s) while still promoting the hottest 6% of misses into the 367 GB/s GDDR7 GPU cache.

### 4. Pure `draft-dflash2` (`n=4`, `--spec-draft-p-min 0`, NO `ngram-mod`) + Lossless `Q4_0` Drafter
- **Why `DFlash2` crushes baked MTP (`blk.40`):** Using external `DFlash2` skips loading Qwen4's 600 MB baked MTP layer (saving RAM & VRAM) and avoids allocating a second 128K–512K KV cache for `blk.40` (which caused 512K MTP to OOM by 375 MiB). `DFlash2` uses a tiny fixed sliding window (<10 MiB) and proposes 4 tokens in one parallel diffusion pass — turning memory-bound 1-token CPU decode into high-intensity **5-token AVX-VNNI batch verification**.
- **Do NOT combine with `ngram-mod`:** Every run combining `draft-dflash2,ngram-mod` regressed throughput by **-10 to -14 tok/s** (e.g., 128K dropped from `79.1` → `68.5 tok/s` code).
- **Drafter `Q4_0` + `-ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch 16`:** Frees ~200–400 MiB VRAM purely for extra GPU MoE cache — boosting **256K by +11.1 tok/s** (`61.1 → 72.2`) and **doubling 512K** from `23.7` (`c0`) → **`46.0 tok/s`** (`c400`).

### 5. Keep KV Cache ON GPU (`-ctk q4_0 -ctv q4_0`), Never `-nkvo`
Offloading KV cache to RAM (`-nkvo`) to free more GPU MoE cache backfired massively: **256K collapsed from `72.2 tok/s` down to `23.7 tok/s` (`-3×`)**. Because Qwen4 uses hybrid attention (only 10 of 40 layers are QSA sparse attention; 30 layers are fixed-state Gated DeltaNet), `q4_0` KV fits all the way up to **512K** directly inside 8 GB VRAM.

---

## 5. Full Benchmark Progression & Head-to-Head Engine Comparison

Selected milestones from **56 automated benchmark runs** (full raw JSON logs in [`benchmarks/results/`](benchmarks/results)):

| Stage / Configuration | Engine | Ctx | Code | Prose | JSON | Avg | Peak `tg_3s` | VRAM / Free RAM | Finding |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Stock `NInfer-all` host experts + MTP `n=2` | `NInfer-all` | 32K | 24.85 | 23.81 | 24.79 | 24.48 | 28.1 | 7.59 / 9.5 GB | WDDM pinned cap spilled 7.33 GiB experts to disk |
| Tuned `NInfer-all` (`nvfp4` KV + CUDA Graph) | `NInfer-all` | 16K | 26.60 | 27.73 | 27.90 | 27.41 | — | 7.45 / 12.4 GB | Still bottlenecked by WDDM 9.84 GiB pin ceiling |
| Baseline plain decode (`-cmoe`, `c2500`, `s0.65`) | `llama.cpp` | 32K | 36.07 | 36.14 | 35.81 | 36.01 | 37.5 | 6.98 / 3.1 GB | Clean starting baseline |
| + Baked MTP (`draft-mtp`, `n=2`, `c3000`) | `llama.cpp` | 32K | 48.27 | 43.29 | 48.36 | 46.64 | 52.4 | 7.34 / 1.9 GB | +10.6 tok/s from built-in MTP |
| + `cpu-share=0.90` + High Perf + `ub 256` | `llama.cpp` | 32K | 57.65 | 50.42 | 59.01 | 55.69 | 62.9 | 7.65 / 3.3 GB | Eliminates unpinned H2D stalls |
| + **Core 0 free (`-t 7 --cpu-mask 0x5554 --poll 100`)** | `llama.cpp` | 32K | 66.96 | 61.00 | 71.80 | 66.59 | 75.9 | 7.58 / 3.7 GB | **+11.2 tok/s** eliminating Core-0 DPC contention |
| + **`-lm none --lazy-mode auto` (`CPU_REPACK`)** | `llama.cpp` | 32K | 72.88 | 61.93 | 74.76 | 69.86 | 78.3 | 7.62 / 3.7 GB | AVX-VNNI repacking + 1.4 GB lower RAM |
| **32K MAX SPEED (`DFlash2 Q8_0`, `n=4`, `c3450`)** | **`llama.cpp`** | **32K** | **82.27** | **66.36** | **80.90** | **76.51** | **88.0** | **7.54 / 5.2 GB** | Best overall throughput |
| **128K DAILY CHAMPION (`DFlash2 Q4_0`, `n=4`, `c3100`)** | **`llama.cpp`** | **128K** | **79.06** | **52.86** | **74.75** | **68.89** | **86.0** | **7.72 / 4.7 GB** | Best daily driver (4/4 code + 29K NIAH PASS) |
| **256K LONG CTX (`DFlash2 Q4_0`, `n=4`, `c2150`)** | **`llama.cpp`** | **256K** | **72.24** | **51.75** | **69.71** | **64.57** | **75.0** | **7.71 / 4.2 GB** | +11.1 tok/s over `Q8_0` drafter (`c1850`) |
| **512K ULTRA CTX (`DFlash2 Q4_0`, `n=4`, `c400`)** | **`llama.cpp`** | **512K** | **45.97** | **32.48** | **42.97** | **40.47** | **49.9** | **7.67 / 4.0 GB** | **2.04× faster** than `c0` (`23.66` code) |
| *Negative ablation:* 512K with `c0` (`DFlash2 Q8_0`) | `llama.cpp` | 512K | 23.66 | 17.82 | — | 19.80 | — | 7.80 / 3.4 GB | Shows massive value of even 400 MiB GPU MoE cache |
| *Negative ablation:* 256K with `-nkvo` (CPU KV) | `llama.cpp` | 256K | 23.69 | 18.14 | — | 19.53 | 30.2 | 7.68 / 3.0 GB | GPU KV is 3.3× faster than RAM KV |
| *Negative ablation:* 128K `DFlash2` + `ngram-mod` | `llama.cpp` | 128K | 68.53 | 54.02 | 64.92 | 60.24 | — | 7.28 / 4.4 GB | `ngram-mod` hurts by -10.5 tok/s on code |

### Why `llama.cpp b12977` Beat `NInfer-all 2026-12-04.1` by ~3× on Windows
`NInfer-all` was tested head-to-head on the exact same `UD-IQ4_XS` weights (converted locally, calibrated for `sm_120a` via `ninfer-calibrate.exe`, with `nvfp4` KV cache and CUDA Graphs). On Windows WDDM with 32 GB RAM, `cudaHostAlloc` capped pinned host memory at **`9,840 MiB`**, forcing `NInfer-all` to stream **`7,328 MiB`** of routed experts from NVMe disk on every pass (`27.4 tok/s`). `llama.cpp` instead holds all ~15.5 GiB of routed experts in pageable RAM (zero disk spill) while keeping only the 10.73 GiB n-gram table lazy on NVMe.

---

## 6. December 2026 Inference Ecosystem Audit

Audited directly against upstream repositories and releases as of **December 4, 2026**:

| Engine | Qwen4-35B-A3B Status | 8 GB VRAM + Windows Fit | Verdict |
| --- | --- | --- | --- |
| **`ggml-org/llama.cpp` (`b12977`)** | Full Day-0 `qwen4exp`, `--moe-cache-mib`, `--moe-cache-cpu-share`, `--lazy-mode`, `draft-dflash2` | Prebuilt Win x64 CUDA 13.5 + Alder Lake AVX-VNNI; zero expert disk spill | **Winner (72–88 tok/s)** |
| **`iamwavecut/ninfer-all` (`2026-12-04.1`)** | Day-0 `qwen4_exp`, calibrated `sm_120a`, NVFP4 KV, CUDA Graphs | Prebuilt Win x64 CUDA 13.4; hit Windows WDDM 9.84 GiB pin cap | **Benchmarked (27.4 tok/s)** |
| **`jesdga95/basalt`** | PR `#1263` merged Dec 4 on `main` (not yet in `v0.6.2` binary) | Targets 16–32 GB Blackwell; open 8 GB Issue `#427` | Watch once `v0.6.3` ships |
| **`FlashML-org/FreeToken`** | Issue `#979` / PR `#983` open | Linux x86_64 wheels only | Not ready for native Windows |
| **`ikawrakow/ik_llama.cpp`** | PR `#3083` merged Dec 4 (`-dple` + MTP) | No Win release binaries; lacks dynamic GPU MoE cache & `draft-dflash2` | Slower static offload |
| **`KTransformers`** | Issue `#2179` open | No Qwen4 support yet | Incompatible |
| **`vLLM` / `SGLang` / `RadixArk`** | Full datacenter NVFP4 + DFlash2 | Linux-only, requires full VRAM residency (~22+ GiB) | Incompatible with 8 GB |
| **`ExLlamaV3`** | Open PRs `#660` / `#661` | 50–57 GB experimental `.rad` builds | Immature for 8 GB / 32 GB |

---

## 7. Quantization Quality & Intelligence Analysis (`UD-IQ4_XS` vs Original BF16)

### Published Quality vs. Original BF16 (`unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ4_XS`)
- **4-Bench Accuracy:** **95.2%** vs **95.3%** native BF16 (**-0.1%**)
- **Mean KLD vs. BF16:** **`0.0532`** (very low output distribution drift)
- **Top-1 Token Agreement vs. BF16:** **`91.83%`**
- **Long-Context RULER (32K–128K):** **`1.000`** (matches `UD-Q4_K_XL`)

### Exact Tensor Precision Inside `UD-IQ4_XS` (Inspected Directly from GGUF)
`UD-IQ4_XS` is **not** a uniform 4-bit quant — every intelligence-critical component stays at 5-bit to 32-bit precision:

| Model Component | Exact Tensor Types in `UD-IQ4_XS` | Size | Why It Matters |
| --- | --- | ---: | --- |
| **MoE Router Gates** (`ffn_gate_inp`) | **100% `F32`** | 0.09 GB | Zero error in expert selection |
| **Shared Experts** (active every token) | **100% `Q8_0`** | 0.13 GB | Virtually lossless baseline path |
| **Attention & Gated DeltaNet** (`attn`/`ssm`) | **`Q8_0`** (0.65) + **`Q5_K`** (0.54) + **`Q6_K`** (0.07) | 1.27 GB | Zero 4-bit attention weights |
| **Token Embeddings & LM Head** | **`Q6_K`** (0.42) + **`Q5_K`** (0.35) | 0.77 GB | Clean code syntax & token fidelity |
| **Norms & PLE Gates** | **`Q8_0` / `Q6_K` / `BF16` / `F32`** | 0.23 GB | Preserves activation scaling |
| **Routed MoE Experts** | **`IQ4_XS`** (11.41) + **`Q4_K`** (6.04) + **`Q5_K`** (0.55) | 18.00 GB | Sensitive layers upgraded via imatrix |
| **PLE / Engram N-gram Table** (Shard 2) | **`IQ4_NL`** | 11.52 GB* | Streamed lazily from NVMe |

*\*11.52 GB decimal = 10.73 GiB binary.*

### Speculative Drafter & KV Cache Fidelity
- **`DFlash2 Q4_0` drafter:** **100% mathematically lossless** on target outputs (every drafted token is verified against the exact target `UD-IQ4_XS` logits; verified bit-exact `787`-token generation on `coding_lru_ttl` across `Q8_0` and `Q4_0` drafters).
- **`q4_0` KV cache (`-ctk q4_0 -ctv q4_0`):** Adds a minor ~3–6% perplexity trade-off vs BF16 KV on the 10 sparse attention layers (30 DeltaNet layers have no KV cache). If you want maximum K-cache fidelity on strict long-context reasoning at 32K–128K, change `-ctk q4_0` → **`-ctk q8_0`** (keeping V at `q4_0`) and reduce `--moe-cache-mib` by ~300–400 MiB (~3–5 tok/s cost).

---

## 8. Coding, Reasoning & Long-Context Validation

Tested directly against the **128K Daily Champion** (`UD-IQ4_XS` + `DFlash2 Q4_0` + `q4_0` KV):

### Executable Python & Math Suite (`benchmarks/quality_eval.py`) — **4 / 4 PASSED (100%)**
| Test | Thinking | Tokens | Time | End-to-End Speed | Result |
| --- | :---: | ---: | ---: | ---: | :---: |
| `coding_lru_ttl` — O(1) doubly-linked-list TTL-aware LRU cache (no `OrderedDict`, `FakeClock` expiry/eviction assertions) | Off | 787 | 10.39 s | **75.7 tok/s** | **PASS** |
| `coding_dijkstra_shortest_count` — Shortest-path counting mod $10^9+7$ with parallel & zero-weight edges | On | 2,872 | 35.61 s | **80.65 tok/s** | **PASS** |
| `coding_bugfix_interval_merge` — Fix multi-bug unsorted overlapping half-open interval subtraction | Off | 331 | 5.53 s | **59.9 tok/s** | **PASS** |
| `reasoning_math_combinatorics` — 5-digit strictly increasing multiples of 5 (`expected=1`, i.e. `12345`) | On | 226 | 3.63 s | **62.3 tok/s** | **PASS** |

### Long-Context Needle-in-a-Haystack Retrieval
| Profile | Prompt Length | Prefill Speed | Exact Recall (Key + Backoff + Retry Cap) |
| --- | ---: | ---: | :---: |
| **128K Daily Champion** | **29,165 tokens** | **228–254 tok/s** | **PASS (100%)** |
| **256K Long Context** | **29,165 tokens** | **246–257 tok/s** | **PASS (100%)** |
| **512K Ultra Context** | **14,605 tokens** | **248.8 tok/s** | **PASS (100%)** |

---

## 9. Reproducing the Benchmarks

Standardized Python scripts (stdlib only — zero third-party `pip` dependencies):

```bash
# 1. Run throughput + 8K/16K needle benchmark against a running server on :8080
python benchmarks/bench_suite.py --url http://127.0.0.1:8080 --model qwen4-35b-a3b --warmup

# 2. Run executable Python/math unit-test quality suite
python benchmarks/quality_eval.py --url http://127.0.0.1:8080 --model qwen4-35b-a3b

# 3. Automated server launcher + VRAM/RAM telemetry + JSON logger
python benchmarks/run_server_bench.py --name my_test --out-dir results -- bin/llama/llama-server.exe ...
```

*(Methodology note: In raw `.bench.json` logs under [`benchmarks/results/`](benchmarks/results), `json_structured` intentionally caps generation at `max_tokens=600` for apples-to-apples decode speed measurement, which can truncate the 6-service manifest mid-JSON and set `"json_valid": false` even though the generated JSON prefix is syntactically valid.)*

---

## 10. Extra Tuning Tips & Future Speedups

- **Enable DDR5 XMP in BIOS:** All benchmarks above were recorded at JEDEC `4800 MT/s` (`51.6 GB/s`). Enabling XMP (`5200–6400 MT/s`) provides an immediate free bandwidth lift across every profile (+4–6 tok/s at `5200 MT/s`, up to +15–20 tok/s at `6000–6400 MT/s`).
- **Have 12 GB or 16 GB VRAM?** Keep all flags identical and increase `--moe-cache-mib` to `6500–7000` (12 GB) or `10000–11000` (16 GB) to push well past **100+ tok/s**.
- **Watch `llama.cpp` PR `#33612`:** Upstream Windows mmap host-memory pinning support will further accelerate PCIe Gen 5 x8 expert transfers.
- **License:** Scripts and benchmark harnesses in this repository are released under the [MIT License](LICENSE). Model weights (`Qwen4-35B-A3B`, `DFlash2`) and `llama.cpp` remain subject to their respective upstream licenses.
