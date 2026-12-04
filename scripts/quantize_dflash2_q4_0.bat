@echo off
setlocal
title Quantize DFlash2 Drafter (Q8_0 -> Q4_0, 100%% Lossless on Target Model Output)

set "REPO_ROOT=%~dp0.."
if not defined LLAMA_QUANT set "LLAMA_QUANT=%REPO_ROOT%\bin\llama\llama-quantize.exe"
if not defined SRC_DRAFT   set "SRC_DRAFT=%REPO_ROOT%\models\dflash2-Qwen4-35B-A3B-Q8_0.gguf"
if not defined DST_DRAFT   set "DST_DRAFT=%REPO_ROOT%\models\dflash2-Qwen4-35B-A3B-Q4_0.gguf"

if not exist "%LLAMA_QUANT%" (
    echo [ERROR] llama-quantize.exe not found at: %LLAMA_QUANT%
    pause
    exit /b 1
)
if not exist "%SRC_DRAFT%" (
    echo [ERROR] Source DFlash2 Q8_0 GGUF not found at: %SRC_DRAFT%
    echo         Download from: https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF
    pause
    exit /b 1
)

echo Quantizing DFlash2 drafter (411 MiB Q8_0 -^> ~223 MiB Q4_0)...
echo Note: Target model intelligence is 100%% unaffected (speculative decoding verifies every token).
"%LLAMA_QUANT%" --allow-requantize "%SRC_DRAFT%" "%DST_DRAFT%" Q4_0
if errorlevel 1 (
    echo [ERROR] Quantization failed.
    pause
    exit /b 1
)
echo Done: %DST_DRAFT%
pause
