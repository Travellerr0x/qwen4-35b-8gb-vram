@echo off
setlocal
title Qwen4-35B-A3B (UD-IQ4_XS) - 128K Daily Champion (DFlash2 Q4_0 + GPU MoE Cache)

REM ============================================================================
REM Configure paths below (or set LLAMA_BIN / MODEL_PATH / DRAFT_PATH env vars)
REM Default layout assumes binaries in ..\bin\llama\ and models in ..\models\
REM ============================================================================
set "REPO_ROOT=%~dp0.."
if not defined LLAMA_BIN  set "LLAMA_BIN=%REPO_ROOT%\bin\llama\llama-server.exe"
if not defined MODEL_PATH set "MODEL_PATH=%REPO_ROOT%\models\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
if not defined DRAFT_PATH set "DRAFT_PATH=%REPO_ROOT%\models\dflash2-Qwen4-35B-A3B-Q4_0.gguf"

REM CPU Affinity: 0x5554 = 7 P-cores on Intel 8P+4E (leaves Core 0 free for CUDA/WDDM).
REM See README.md for masks for 6-core, 8-core, or AMD Ryzen CPUs.
if not defined CPU_THREADS set "CPU_THREADS=7"
if not defined CPU_MASK    set "CPU_MASK=0x5554"

REM GPU MoE Cache (MiB): 3000 MiB leaves safe desktop/Chrome headroom on 8 GB VRAM.
if not defined MOE_CACHE_MIB set "MOE_CACHE_MIB=3000"

echo ============================================================================
echo  Qwen4-35B-A3B UD-IQ4_XS ^| 128K Daily Champion ^| 8 GB VRAM + 32 GB RAM
echo  Web UI  : http://127.0.0.1:8080
echo  API Base: http://127.0.0.1:8080/v1  (model: qwen4-35b-a3b)
echo ============================================================================

if not exist "%LLAMA_BIN%" (
    echo [ERROR] llama-server.exe not found at: %LLAMA_BIN%
    echo         Download llama.cpp b12977+ CUDA release and update LLAMA_BIN.
    pause
    exit /b 1
)
if not exist "%MODEL_PATH%" (
    echo [ERROR] Model shard 1 not found at: %MODEL_PATH%
    echo         Download both UD-IQ4_XS shards from unsloth/Qwen4-35B-A3B-GGUF.
    pause
    exit /b 1
)
if not exist "%DRAFT_PATH%" (
    echo [ERROR] DFlash2 Q4_0 drafter not found at: %DRAFT_PATH%
    echo         Run scripts\quantize_dflash2_q4_0.bat first, or point DRAFT_PATH to Q8_0.
    pause
    exit /b 1
)

REM Switch to Windows High Performance power plan for locked P-core boost clocks
powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c >nul 2>&1

"%LLAMA_BIN%" ^
  -m "%MODEL_PATH%" ^
  -md "%DRAFT_PATH%" ^
  -ngl 999 -ngld 999 -cmoe ^
  -ot "per_layer_token_embd|token_embd=CPU" ^
  --moe-cache-mib %MOE_CACHE_MIB% --moe-cache-cpu-share 0.94 ^
  -lm none --lazy-mode auto ^
  -fa on -ctk q4_0 -ctv q4_0 ^
  -ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch 16 ^
  -c 131072 -np 1 -b 2048 -ub 128 ^
  -t %CPU_THREADS% --cpu-mask %CPU_MASK% --cpu-strict 1 --poll 100 --prio 2 ^
  --spec-type draft-dflash2 --spec-draft-n-max 4 --spec-draft-p-min 0 ^
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 ^
  --jinja --fit off --alias qwen4-35b-a3b ^
  --host 127.0.0.1 --port 8080 %*
