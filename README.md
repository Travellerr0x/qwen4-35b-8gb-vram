# Qwen4-35B-A3B on 8 GB VRAM: Up to 82 tok/s with Hybrid CPU–GPU Inference

Reproducible Windows inference benchmarks, tuning methodology, and launch scripts for running [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-IQ4_XS`) on an **8 GB RTX 5060 Ti + 32 GB DDR5-4800** desktop using [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`b12977`), dynamic GPU MoE expert caching, Core-0 CPU affinity tuning, and [`DFlash2`](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF) speculative decoding.

[![Engine](https://img.shields.io/badge/Engine-llama.cpp%20b12977-blue)](https://github.com/ggml-org/llama.cpp)
[![Weights](https://img.shields.io/badge/Weights-Unsloth%20UD--IQ4__XS-orange)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
[![Speculative](https://img.shields.io/badge/Drafter-DFlash2-brightgreen)](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF)
[![GPU](https://img.shields.io/badge/Tested%20GPU-RTX%205060%20Ti%208GB-76B900)](#1-test-system--measured-bandwidth)
[![Logs](https://img.shields.io/badge/Logged%20Runs-60%2B%20JSON-purple)](benchmarks/results)

On an 8 GB VRAM / 32 GB RAM Windows PC, `Qwen4-35B-A3B` runs around **24–36 tok/s** out of the box (`24.5–27.4 tok/s` on `NInfer-all`, `36.0 tok/s` on stock `llama.cpp`). Combining five targeted CPU, GPU cache, and speculative-decoding optimizations lifts short-prompt code throughput to **79–82 tok/s** (**+127% over stock `llama.cpp`**), sustains **63.1 tok/s** across 2,500-token code generation, and holds **40.6 tok/s** at **117,000 active tokens** in context — without further quantizing the main `UD-IQ4_XS` model weights.

*(This is an inference configuration and benchmarking repository using existing upstream `UD-IQ4_XS` and `DFlash2` GGUF weights, not a newly trained or fine-tuned checkpoint.)*

---

## Summary Results (Windows 11, 8 GB VRAM + 32 GB RAM)

### Short-Prompt Throughput by Configured Context Profile
Measured on `UD-IQ4_XS` (`temperature=0`, 512–600 decode tokens per prompt, warm GPU MoE cache):

| Profile | Configured Context | Validated Retrieval | GPU MoE Cache | Code (tok/s) | Prose (tok/s) | JSON (tok/s) | Avg (tok/s) | Peak `tg_3s` | VRAM / Free RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **32K Max Speed** (`DFlash2 Q8_0`) | 32,768 | — | 3450 MiB | **82.27** | **66.36** | **80.90** | **76.51** | **88.0** | 7.54 GB / 5.2 GB |
| **128K Daily** (`DFlash2 Q4_0`) | 131,072 | **116,981 tok (PASS)** | 3100 MiB* | **79.06** | **52.86** | **74.75** | **68.89** | **86.0** | 7.72 GB / 4.7 GB |
| **256K Long Context** (`DFlash2 Q4_0`) | 262,144 | **29,165 tok (PASS)** | 2150 MiB* | **72.24** | **51.75** | **69.71** | **64.57** | **75.0** | 7.71 GB / 4.2 GB |
| **512K Ultra Context** (`DFlash2 Q4_0`) | 524,288 | **14,605 tok (PASS)** | 400 MiB | **45.97** | **32.48** | **42.97** | **40.47** | **49.9** | 7.67 GB / 4.0 GB |

*\*Launch scripts default to `3000 MiB` (128K) and `2100 MiB` (256K) to leave extra Windows DWM VRAM headroom.*  
*\*Structured code/JSON runs faster than creative prose because `DFlash2` achieves ~48–50% draft acceptance on code/JSON vs ~25–33% on prose.*

### Sustained Generation (2.5K–3.5K Output) & Deep Context Scaling (128K Profile)
Measured with both server-reported and independent client-side streaming timers ([`benchmarks/results/validation/`](benchmarks/results/validation)):

| Workload (128K Daily Profile) | Prompt Tokens | Output Tokens | TTFT | Total Time | Server `tg` | Client `tg` | End-to-End `tg` | Draft Acc. | VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2.5K Code** (`mini_raft.py` + tests) | 185 | 2,500 | 1.59 s | 41.17 s | **63.13 tok/s** | **63.13 tok/s** | 60.72 tok/s | 42.6% | 7.58 GB |
| **3.5K Architecture Spec** (technical prose) | 229 | 3,500 | 1.70 s | 71.60 s | **50.06 tok/s** | **50.06 tok/s** | 48.89 tok/s | 29.2% | 7.54 GB |
| **117K Active Context** (NIAH @ 89.3% full) | **116,981** | 216 | 530.85 s *(220.4 tok/s pp)* | 536.15 s | **40.60 tok/s** | **40.58 tok/s** | 0.40 tok/s* | 39.0% | 7.68 GB |

*\*At 116,981 prompt tokens, total wall time is dominated by the one-time 530.85 s prefill (`220.42 tok/s` server / `220.37 tok/s` client). Subsequent turns on the same prefix reuse the cached KV state.*

---

## Table of Contents

1. [Test System & Measured Bandwidth](#1-test-system--measured-bandwidth)
2. [Estimated Scaling on Other Hardware](#2-estimated-scaling-on-other-hardware)
3. [Quick Start (Windows)](#3-quick-start-windows)
4. [The 5 Key Optimizations](#4-the-5-key-optimizations)
5. [Optimization Progression & Negative Experiments](#5-optimization-progression--negative-experiments)
6. [December 2026 Inference Ecosystem Snapshot](#6-december-2026-inference-ecosystem-snapshot)
7. [Weights, Drafter, and KV Cache Precision](#7-weights-drafter-and-kv-cache-precision)
8. [Quality Evaluation (A/B Baseline Comparison & Determinism)](#8-quality-evaluation-ab-baseline-comparison--determinism)
9. [Reproducing the Benchmarks](#9-reproducing-the-benchmarks)
10. [Additional Notes & Future Gains](#10-additional-notes--future-gains)

---

## 1. Test System & Measured Bandwidth

All hardware numbers below were measured directly on the benchmark system (December 4, 2026):

| Component | Measured Spec / Bandwidth | Notes |
| --- | --- | --- |
| **OS** | Windows 11 Pro (`10.0.26300`, 64-bit) | High Performance power plan enabled during benchmarks |
| **CPU** | Intel Core i7-12700F (8P + 4E, 12C / 20T) | L2 12 MiB, L3 25 MiB; AVX2 + AVX-VNNI (`ggml-cpu-alderlake.dll`) |
| **CPU Topology** | P-cores `[0,1]..[14,15]` (`0x5554` = 7P excluding Core 0); E-cores `[16..19]` | Auto-detected via Win32 `GetLogicalProcessorInformationEx` |
| **GPU** | NVIDIA GeForce RTX 5060 Ti 8GB (`sm_120`, 36 SMs) | `8151 MiB` GDDR7 (~7013 MiB free idle), Driver `610.88` / CUDA UMD `13.3` |
| **VRAM Bandwidth** | **367.4 GB/s** (512 MB D2D copy) | ~82% of 448 GB/s GDDR7 theoretical peak |
| **PCIe Bandwidth** | **18.19 GB/s H2D** \| **15.43 GB/s D2H** \| **18.06 GB/s** (2 MB chunks) | Active PCIe Gen 5 x8 link |
| **System RAM** | 32 GB (2 × 16 GB) Team Group `UD5-5200` (Dual-Channel) | Running at JEDEC **4800 MT/s** (XMP disabled during all runs) |
| **RAM Bandwidth** | **51.60 GB/s** (8-thread copy) \| **28.77 GB/s** (1-thread copy) | Main bottleneck for CPU-side MoE cache misses |
| **Storage** | WD Blue SN5000 1TB NVMe SSD | Streams the 10.73 GiB `IQ4_NL` PLE/Engram n-gram shard lazily |

---

## 2. Estimated Scaling on Other Hardware

The table below gives analytical estimates for other hardware tiers based on the measured RAM/VRAM bottlenecks above (not directly benchmarked on those machines):

| Component | Baseline Requirement | Estimated Scaling on Other Configurations *(Unmeasured)* |
| --- | --- | --- |
| **System RAM *(Primary Bottleneck)*** | **32 GB dual-channel DDR5** (~50+ GB/s) | **16 GB RAM:** cannot keep the ~15.5 GiB routed experts resident → heavy NVMe paging (single-digit tok/s).<br>**32 GB DDR4 (~30–35 GB/s):** functional, expect roughly ~45–55 tok/s on short code prompts.<br>**DDR5-6000/6400 (~70–80 GB/s):** roughly ~95–105 tok/s on short code prompts with an 8 GB GPU. |
| **GPU** | **8 GB VRAM** (RTX 4060 / 4060 Ti / 5060 / 5060 Ti) | **12–16 GB GPUs** can raise `--moe-cache-mib` to `6500–11000` MiB, dramatically reducing CPU misses and pushing past ~100+ tok/s. |
| **CPU** | **8+ P-cores** with **AVX-VNNI** (Intel 12th–14th Gen / Core Ultra) or **AVX-512** (Ryzen 7000/9000) | Leave Core 0 free for Windows/CUDA. Zen 4/5 AVX-512 + DDR5-6000 should perform strongly on `CPU_REPACK` 5-token verification. |
| **Storage** | **NVMe SSD** (PCIe Gen 3/4) | Needed for low-latency lazy reads from the 10.73 GiB PLE/Engram shard; SATA SSDs or HDDs will stutter. |

---

## 3. Quick Start (Windows)

### Step 1: Download `llama.cpp` (`b12977+` CUDA Windows x64)
Grab the Windows x64 CUDA build + `cudart` archive from [`ggml-org/llama.cpp` Releases](https://github.com/ggml-org/llama.cpp/releases) and extract into `bin/llama/`.

### Step 2: Download Model Weights & `DFlash2` Drafter
Place the `.gguf` files into `models/`:

1. **Main Model (`UD-IQ4_XS`, 2 shards, ~29.8 GiB total)** from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF):
   - `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (19.11 GiB — main weights & routed experts)
   - `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` (10.73 GiB — `IQ4_NL` PLE/Engram n-gram table)
2. **`DFlash2` Speculative Drafter (`Q8_0`, 411.2 MiB)** from [`foobarbif/Qwen4-35B-A3B-DFlash2-GGUF`](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF):
   - `dflash2-Qwen4-35B-A3B-Q8_0.gguf`

### Step 3: Quantize *Only* the `DFlash2` Drafter (`Q8_0` → `Q4_0`)
For the **128K / 256K / 512K** profiles, requantizing the external drafter (`411.2 MiB` → `222.8 MiB`) frees ~190 MiB of VRAM for the GPU MoE cache without touching the main model weights. Run [`scripts/quantize_dflash2_q4_0.bat`](scripts/quantize_dflash2_q4_0.bat) (~1.3 seconds):

```bat
bin\llama\llama-quantize.exe --allow-requantize ^
  models\dflash2-Qwen4-35B-A3B-Q8_0.gguf ^
  models\dflash2-Qwen4-35B-A3B-Q4_0.gguf Q4_0
```

### Step 4: Launch a Profile
All launchers expose the built-in Web UI (`http://127.0.0.1:8080`) and OpenAI-compatible API (`http://127.0.0.1:8080/v1`, model `qwen4-35b-a3b`). They automatically detect your CPU's physical P-core topology (leaving Core 0 free) via [`scripts/detect_cpu_mask.ps1`](scripts/detect_cpu_mask.ps1).

- **Power plan is opt-in:** Launchers do not modify your Windows power plan by default. Set `SET_HIGH_PERF=1` before running if you want locked boost clocks.
- **Custom paths / overrides:** Override `LLAMA_BIN`, `MODEL_PATH`, `DRAFT_PATH`, `CPU_THREADS`, `CPU_MASK`, or `MOE_CACHE_MIB` via environment variables.

| Script | Configured Context | Default MoE Cache | Best For | Short Code / Peak |
| --- | ---: | ---: | --- | --- |
| [`scripts/start_qwen4_128k_daily.bat`](scripts/start_qwen4_128k_daily.bat) | **128K** | 3000 MiB | **Daily driver** (coding agents, IDE, chat) | **79.1 / 86.0 tok/s** |
| [`scripts/start_qwen4_256k_longctx.bat`](scripts/start_qwen4_256k_longctx.bat) | **256K** | 2100 MiB | Large multi-file repo sessions | **72.2 / 75.0 tok/s** |
| [`scripts/start_qwen4_32k_maxspeed.bat`](scripts/start_qwen4_32k_maxspeed.bat) | **32K** | 3450 MiB | Max single-turn speed (`DFlash2 Q8_0`) | **82.3 / 88.0 tok/s** |
| [`scripts/start_qwen4_512k_ultra.bat`](scripts/start_qwen4_512k_ultra.bat) | **512K** | 400 MiB | Half-million context capacity on 8 GB VRAM | **46.0 / 49.9 tok/s** |

### Raw Command (128K Daily Profile, i7-12700F)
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

## 4. The 5 Key Optimizations

### 1. Leave Core 0 Free for CUDA / WDDM (`--cpu-mask 0x5554 --poll 100 --prio 2`) → **+11.2 tok/s**
With `--poll 100 --prio 2`, worker threads spin-wait for minimal dispatch latency. Pinning all 8 P-cores (`0x5555`) starves Core 0, where Windows WDDM and NVIDIA driver DPCs handle GPU submission interrupts. Dropping to 7 physical P-cores excluding Core 0 (`0x5554`) jumped average throughput from `55.7` → `66.6 tok/s` (`+11.2 tok/s` on code/JSON). [`scripts/detect_cpu_mask.ps1`](scripts/detect_cpu_mask.ps1) computes this mask automatically on both Intel hybrid and AMD Ryzen CPUs.

### 2. `-lm none --lazy-mode auto` (`CPU_REPACK` AVX-VNNI) → **+5.5 tok/s decode, +54% prefill, -1.4 GB RAM**
Under standard `mmap` (`-lm auto`), `llama.cpp` cannot repack CPU-resident `Q4_K`/`IQ4_XS` expert tensors into interleaved AVX-VNNI / AVX-512 layouts. Passing `-lm none --lazy-mode auto` enables `CPU_REPACK` for all RAM-resident routed experts while still streaming Shard 2 (the 10.73 GiB `IQ4_NL` PLE/Engram n-gram table) lazily from NVMe.

### 3. `--moe-cache-cpu-share 0.94` → **+9.0 tok/s**
On Windows, pageable host expert weights cannot use zero-copy pinned DMA into VRAM without stalling:
- `0.65` (default) causes frequent unpinned H2D stalls (`46.6 tok/s`).
- `1.00` runs every cache miss on CPU, freezing the GPU cache from promoting newly hot experts (`47.6 tok/s`).
- **`0.94`** handles 94% of misses via DDR5 CPU SIMD (~51.6 GB/s) while continuously promoting the hottest 6% of misses into the 367 GB/s GDDR7 cache.

### 4. Pure `draft-dflash2` (`n=4`, `--spec-draft-p-min 0`, no `ngram-mod`) + `Q4_0` Drafter
- **Beats baked MTP (`blk.40`) on long context:** External `DFlash2` skips loading Qwen4's 600 MB baked MTP block and avoids allocating a second 128K–512K KV cache (which caused 512K MTP to OOM by 375 MiB). It proposes 4 tokens in one parallel diffusion pass, turning bandwidth-bound 1-token CPU decode into 5-token AVX-VNNI batch verification.
- **Skip `ngram-mod`:** Stacking `draft-dflash2,ngram-mod` consistently regressed speed by **-10 to -14 tok/s** (e.g., 128K dropped from `79.1` → `68.5 tok/s`).
- **`Q4_0` drafter + `-ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch 16`:** Reclaims ~200–400 MiB of VRAM directly for the GPU MoE cache — boosting 256K by `+11.1 tok/s` (`61.1 → 72.2`) and doubling 512K (`23.7 → 46.0 tok/s`).

### 5. Keep KV Cache on GPU (`-ctk q4_0 -ctv q4_0`), Avoid `-nkvo`
Moving KV cache to system RAM (`-nkvo`) to free GPU cache backfired badly: 256K dropped from `72.2` → `23.7 tok/s` (`-3×`). Because only 10 of Qwen4's 40 layers use QSA sparse attention (the other 30 are fixed-state Gated DeltaNet), `q4_0` KV fits all the way to 512K directly inside 8 GB VRAM.

---

## 5. Optimization Progression & Negative Experiments

Selected milestones from 56 automated benchmark sweeps (all raw JSON logs in [`benchmarks/results/`](benchmarks/results)):

| Stage / Configuration | Engine | Ctx | Code | Prose | JSON | Avg | Peak `tg_3s` | VRAM / Free RAM | Result |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Stock `NInfer-all` host experts + MTP `n=2` | `NInfer-all` | 32K | 24.85 | 23.81 | 24.79 | 24.48 | 28.1 | 7.59 / 9.5 GB | WDDM pinned cap spilled 7.33 GiB experts to NVMe |
| Tuned `NInfer-all` (`nvfp4` KV + CUDA Graph) | `NInfer-all` | 16K | 26.60 | 27.73 | 27.90 | 27.41 | — | 7.45 / 12.4 GB | Still capped at 9.84 GiB pinned host RAM |
| Stock `llama.cpp` (`-cmoe`, `c2500`, `s0.65`) | `llama.cpp` | 32K | 36.07 | 36.14 | 35.81 | 36.01 | 37.5 | 6.98 / 3.1 GB | Baseline |
| + Baked MTP (`draft-mtp`, `n=2`, `c3000`) | `llama.cpp` | 32K | 48.27 | 43.29 | 48.36 | 46.64 | 52.4 | 7.34 / 1.9 GB | +10.6 tok/s |
| + `cpu-share=0.90` + High Perf + `ub 256` | `llama.cpp` | 32K | 57.65 | 50.42 | 59.01 | 55.69 | 62.9 | 7.65 / 3.3 GB | Removes unpinned H2D stalls |
| + Core 0 free (`-t 7 --cpu-mask 0x5554 --poll 100`) | `llama.cpp` | 32K | 66.96 | 61.00 | 71.80 | 66.59 | 75.9 | 7.58 / 3.7 GB | +11.2 tok/s eliminating Core-0 contention |
| + `-lm none --lazy-mode auto` (`CPU_REPACK`) | `llama.cpp` | 32K | 72.88 | 61.93 | 74.76 | 69.86 | 78.3 | 7.62 / 3.7 GB | AVX-VNNI repacking + 1.4 GB less RAM |
| **32K Max Speed (`DFlash2 Q8_0`, `n=4`, `c3450`)** | **`llama.cpp`** | **32K** | **82.27** | **66.36** | **80.90** | **76.51** | **88.0** | **7.54 / 5.2 GB** | Highest short-context throughput |
| **128K Daily (`DFlash2 Q4_0`, `n=4`, `c3100`)** | **`llama.cpp`** | **128K** | **79.06** | **52.86** | **74.75** | **68.89** | **86.0** | **7.72 / 4.7 GB** | Best overall balance |
| **256K Long Ctx (`DFlash2 Q4_0`, `n=4`, `c2150`)** | **`llama.cpp`** | **256K** | **72.24** | **51.75** | **69.71** | **64.57** | **75.0** | **7.71 / 4.2 GB** | +11.1 tok/s vs `Q8_0` drafter (`c1850`) |
| **512K Ultra Ctx (`DFlash2 Q4_0`, `n=4`, `c400`)** | **`llama.cpp`** | **512K** | **45.97** | **32.48** | **42.97** | **40.47** | **49.9** | **7.67 / 4.0 GB** | 2.04× faster than `c0` (`23.66` code) |
| *Negative:* 512K with `c0` (`DFlash2 Q8_0`) | `llama.cpp` | 512K | 23.66 | 17.82 | — | 19.80 | — | 7.80 / 3.4 GB | Even 400 MiB GPU MoE cache doubles speed |
| *Negative:* 256K with `-nkvo` (CPU KV) | `llama.cpp` | 256K | 23.69 | 18.14 | — | 19.53 | 30.2 | 7.68 / 3.0 GB | GPU KV is ~3.3× faster |
| *Negative:* 128K `DFlash2` + `ngram-mod` | `llama.cpp` | 128K | 68.53 | 54.02 | 64.92 | 60.24 | — | 7.28 / 4.4 GB | `ngram-mod` regresses code by -10.5 tok/s |

### Why `llama.cpp` Outperformed `NInfer-all 2026-12-04.1` on 8 GB / 32 GB Windows
`NInfer-all` was benchmarked on the same `UD-IQ4_XS` weights (converted locally, calibrated for `sm_120a`, with `nvfp4` KV and CUDA Graphs). On Windows WDDM with 32 GB RAM, `cudaHostAlloc` capped pinned memory at **9,840 MiB**, forcing `NInfer-all` to stream **7,328 MiB** of routed experts from NVMe (`27.4 tok/s`). `llama.cpp` holds all ~15.5 GiB of routed experts in pageable RAM with zero disk spill and streams only the 10.73 GiB n-gram shard lazily.

---

## 6. December 2026 Inference Ecosystem Snapshot

Audited against upstream repositories and releases as of December 4, 2026:

| Engine | Qwen4-35B-A3B Status | 8 GB VRAM + Windows Fit | Verdict |
| --- | --- | --- | --- |
| **`ggml-org/llama.cpp` (`b12977`)** | Full Day-0 `qwen4exp`, `--moe-cache-mib`, `--moe-cache-cpu-share`, `--lazy-mode`, `draft-dflash2` | Prebuilt Win x64 CUDA 13.5 + Alder Lake AVX-VNNI | **Used (72–88 tok/s)** |
| **`iamwavecut/ninfer-all` (`2026-12-04.1`)** | Day-0 `qwen4_exp`, calibrated `sm_120a`, NVFP4 KV, CUDA Graphs | Hit Windows WDDM 9.84 GiB pinned-RAM cap | **Benchmarked (27.4 tok/s)** |
| **`jesdga95/basalt`** | PR `#1263` merged Dec 4 on `main` (not yet in `v0.6.2` binary) | Targets 16–32 GB Blackwell; open 8 GB Issue `#427` | Watch for `v0.6.3` |
| **`FlashML-org/FreeToken`** | Issue `#979` / PR `#983` open | Linux x86_64 wheels only | Not ready on Windows |
| **`ikawrakow/ik_llama.cpp`** | PR `#3083` merged Dec 4 (`-dple` + MTP) | No Win binaries; lacks dynamic GPU MoE cache & `draft-dflash2` | Static offload only |
| **`KTransformers`** | Issue `#2179` open | No Qwen4 support yet | Unsupported |
| **`vLLM` / `SGLang` / `RadixArk`** | Full datacenter NVFP4 + DFlash2 | Linux-only, full VRAM residency (~22+ GiB) | Incompatible with 8 GB |
| **`ExLlamaV3`** | Open PRs `#660` / `#661` | 50–57 GB experimental `.rad` builds | Too large for 8 GB / 32 GB |

---

## 7. Weights, Drafter, and KV Cache Precision

### Main Weights (`unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ4_XS`)
All benchmarks keep Unsloth's `UD-IQ4_XS` main weights untouched. In Unsloth's published BF16 evaluations for `Qwen4-35B-A3B-UD-IQ4_XS`, the quant retains **95.2%** vs **95.3%** native BF16 on the 4-bench suite (`0.0532` Mean KLD, `91.83%` Top-1 agreement, `1.000` RULER 32K–128K).

Inspecting the GGUF shards directly shows why sensitive layers stay accurate:

| Component | Tensor Types in `UD-IQ4_XS` | Size |
| --- | --- | ---: |
| **MoE Router Gates** (`ffn_gate_inp`) | **100% `F32`** | 0.09 GB |
| **Shared Experts** (active every token) | **100% `Q8_0`** | 0.13 GB |
| **Attention & Gated DeltaNet** (`attn`/`ssm`) | `Q8_0` (0.65) + `Q5_K` (0.54) + `Q6_K` (0.07) | 1.27 GB |
| **Token Embeddings & LM Head** | `Q6_K` (0.42) + `Q5_K` (0.35) | 0.77 GB |
| **Norms & PLE Gates** | `Q8_0` / `Q6_K` / `BF16` / `F32` | 0.23 GB |
| **Routed MoE Experts** | `IQ4_XS` (11.41) + `Q4_K` (6.04) + `Q5_K` (0.55) | 18.00 GB |
| **PLE / Engram N-gram Shard 2** | `IQ4_NL` | 11.52 GB (10.73 GiB) |

### Drafter & KV Cache Trade-Offs
- **`DFlash2 Q4_0` drafter:** Every drafted token is verified against the target `UD-IQ4_XS` logits. In real hybrid GPU+CPU floating-point execution, batch-5 verification kernels (`mul_mat`) and batch-1 decode kernels (`mul_mat_vec`) are not bit-for-bit identical due to floating-point accumulation order (see determinism check below), while preserving target-model task accuracy.
- **`q4_0` KV cache (`-ctk q4_0 -ctv q4_0`):** Only Qwen4's 10 QSA sparse-attention layers store a KV cache (30 DeltaNet layers hold fixed recurrent state). `q4_0` KV enables 128K–512K in 8 GB VRAM with a modest perplexity trade-off relative to `f16` KV. For maximum K-cache precision on 32K–128K tasks, switch `-ctk q4_0` → **`-ctk q8_0`** (keeping V at `q4_0`) and reduce `--moe-cache-mib` by ~300–400 MiB (~3–5 tok/s trade-off).

---

## 8. Quality Evaluation (A/B Baseline Comparison & Determinism)

### A/B Executable Coding & Math Suite (`benchmarks/quality_eval.py` — 12 Tasks)
The expanded 12-task suite covers O(1) TTL-LRU caching, Dijkstra shortest-path counting with zero-weight edges, interval subtraction bugfix, recursive-descent expression parsing, lexicographic topological sort, continuous token-bucket rate limiting, Levenshtein edit-script reconstruction, RFC-4180 CSV parsing, rotated binary-search bugfix, memoized Word Break II, combinatorics, and modular arithmetic.

Comparing the **unoptimized `f16` KV baseline (no speculative drafter)** against the **optimized 128K Daily profile (`q4_0` KV + `DFlash2 Q4_0`)** on the exact same `UD-IQ4_XS` weights ([raw JSON reports](benchmarks/results/validation)):

| Configuration | 12-Task Score | Avg Server `tg` | Avg End-to-End | Failed Tasks |
| --- | :---: | ---: | ---: | --- |
| **Baseline (`f16` KV, no draft, 16K ctx)** | **10 / 12 (83.3%)** | 52.29 tok/s | 45.51 tok/s | `02_dijkstra` (hit 3072-tok thinking cap), `04_expr_eval` |
| **Optimized 128K (`q4_0` KV + `DFlash2 Q4_0`)** | **10 / 12 (83.3%)** | **75.79 tok/s** | **61.82 tok/s** | `02_dijkstra` (hit 3072-tok thinking cap), `05_topo_sort` (type annotation typo) |

### Deterministic Equivalence Check (15 Probes, `temp=0`, `seed=42`)
Testing exact SHA-256 output agreement across 15 diverse 192-token greedy prompts ([probe logs](benchmarks/results/validation)):
- **No-draft `q4_0` KV vs. No-draft `f16` KV:** `2 / 15` exact SHA-256 matches (minor phrasing/formatting ties on remaining prompts).
- **`DFlash2 Q4_0` (`q4_0` KV) vs. No-draft (`q4_0` KV):** `0 / 15` exact SHA-256 matches. Outputs share identical factual answers and long exact prefixes (e.g., 42–122+ identical leading characters) before diverging on close token ties (`nested_list` vs `matrix`) due to batch-5 `mul_mat` vs batch-1 `mul_mat_vec` floating-point accumulation order and dynamic CPU/GPU expert residency.

### Deep Long-Context & Agentic Tool-Use Verification
- **116,981-token Needle-in-a-Haystack (128K profile, 89.3% full):** **PASS** (`220.42 tok/s` prefill, `40.60 tok/s` decode, exact recall of key/multiplier/retry cap and surrounding function names).
- **29,165-token NIAH (256K profile):** **PASS** (`246–257 tok/s` prefill).
- **14,605-token NIAH (512K profile):** **PASS** (`248.8 tok/s` prefill).
- **End-to-end coding agent test ([DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) `@deepseek-ai/dsh`):** Connected via OpenAI-compatible API (`128K` profile) across a 13-step, 15,955-token multi-file debugging session (`54–81 tok/s` with prefix caching); issued parallel `read` + `write` tool calls and fixed all bugs on the first code write (`5/5` unit tests passing).

---

## 9. Reproducing the Benchmarks

All benchmark scripts use the Python standard library only (zero third-party `pip` dependencies):

```bash
# 1. Standard throughput + long-generation (2.5K/3.5K) + needle benchmarks
#    Exports separate server_tg_tps, client_tg_tps, e2e_tg_tps, ttft_s, and timing_source
python benchmarks/bench_suite.py --url http://127.0.0.1:8080 --model qwen4-35b-a3b \
  --tests code_gen,prose_explain,json_structured,long_gen_code_2k,long_gen_arch_3k --warmup

# 2. Expanded 12-task executable coding & math suite
#    --allow-exec is required to execute generated Python (runs in isolated temp dir with `python -I`
#    and scrubbed environment; use a container or VM for untrusted models)
python benchmarks/quality_eval.py --url http://127.0.0.1:8080 --model qwen4-35b-a3b --allow-exec

# 3. 15-prompt deterministic equivalence probes (temp=0, seed=42)
python benchmarks/quality_eval.py --url http://127.0.0.1:8080 --model qwen4-35b-a3b \
  --deterministic-probes probes_run_a.json

# 4. Automated server launcher + VRAM/RAM telemetry + JSON logger
python benchmarks/run_server_bench.py --name my_run --out-dir results -- bin/llama/llama-server.exe ...
```

*(Note on `benchmarks/results/*.bench.json`: `json_structured` caps output at `max_tokens=600` for fixed-length decode throughput comparisons, which truncates the 6-service manifest mid-object and records `"json_valid": false`.)*

---

## 10. Additional Notes & Future Gains

- **DDR5 XMP:** All benchmarks here were recorded at JEDEC `4800 MT/s` (`51.6 GB/s`). Enabling XMP (`5200–6400 MT/s`) scales CPU-side expert misses proportionally.
- **12 GB / 16 GB GPUs:** Keep the same flags and raise `--moe-cache-mib` to `6500–7000` (12 GB) or `10000–11000` (16 GB).
- **Upstream watch item:** `llama.cpp` PR `#33612` (Windows host-memory pinning for `mmap`'d experts) is worth re-benchmarking once merged.
- **License:** Scripts and benchmark harnesses are released under the [MIT License](LICENSE). Model weights and `llama.cpp` remain under their respective upstream licenses.
