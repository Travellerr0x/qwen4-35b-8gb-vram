@echo off
setlocal
title Qwen4-35B-A3B (UD-IQ4_XS) - 512K Ultra Context ON 8GB GPU (DFlash2 Q4_0)

set "REPO_ROOT=%~dp0.."
if not defined LLAMA_BIN     set "LLAMA_BIN=%REPO_ROOT%\bin\llama\llama-server.exe"
if not defined MODEL_PATH    set "MODEL_PATH=%REPO_ROOT%\models\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
if not defined DRAFT_PATH    set "DRAFT_PATH=%REPO_ROOT%\models\dflash2-Qwen4-35B-A3B-Q4_0.gguf"
if not defined MOE_CACHE_MIB set "MOE_CACHE_MIB=400"

if not defined CPU_MASK (
    for /f "usebackq tokens=1,2 delims==" %%A in (`powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0detect_cpu_mask.ps1"`) do (
        if "%%A"=="CPU_THREADS" if not defined CPU_THREADS set "CPU_THREADS=%%B"
        if "%%A"=="CPU_MASK" set "CPU_MASK=%%B"
    )
)
if not defined CPU_THREADS set "CPU_THREADS=7"
if not defined CPU_MASK    set "CPU_MASK=0x0"

set "MASK_ARG="
if /I not "%CPU_MASK%"=="0x0" set "MASK_ARG=--cpu-mask %CPU_MASK% --cpu-strict 1"

echo ============================================================================
echo  Qwen4-35B-A3B UD-IQ4_XS ^| 512K Context ON GPU ^| MoE Cache %MOE_CACHE_MIB% MiB
echo  CPU     : %CPU_THREADS% threads (mask %CPU_MASK%)
echo  Web UI  : http://127.0.0.1:8080
echo  API Base: http://127.0.0.1:8080/v1  (model: qwen4-35b-a3b)
echo ============================================================================

if not exist "%LLAMA_BIN%"  (echo [ERROR] Missing LLAMA_BIN: %LLAMA_BIN% & pause & exit /b 1)
if not exist "%MODEL_PATH%" (echo [ERROR] Missing MODEL_PATH: %MODEL_PATH% & pause & exit /b 1)
if not exist "%DRAFT_PATH%" (echo [ERROR] Missing DRAFT_PATH: %DRAFT_PATH% & pause & exit /b 1)

if "%SET_HIGH_PERF%"=="1" powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c >nul 2>&1

"%LLAMA_BIN%" ^
  -m "%MODEL_PATH%" ^
  -md "%DRAFT_PATH%" ^
  -ngl 999 -ngld 999 -cmoe ^
  -ot "per_layer_token_embd|token_embd=CPU" ^
  --moe-cache-mib %MOE_CACHE_MIB% --moe-cache-cpu-share 0.94 ^
  -lm none --lazy-mode auto ^
  -fa on -ctk q4_0 -ctv q4_0 ^
  -ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch 16 ^
  -c 524288 -np 1 -b 2048 -ub 128 ^
  -t %CPU_THREADS% %MASK_ARG% --poll 100 --prio 2 ^
  --spec-type draft-dflash2 --spec-draft-n-max 4 --spec-draft-p-min 0 ^
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 ^
  --jinja --fit off --alias qwen4-35b-a3b ^
  --host 127.0.0.1 --port 8080 %*
