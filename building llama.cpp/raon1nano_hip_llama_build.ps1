# Windows / HIP (ROCm) build of KRAFTON's official Raon-1 Nano fork (`raon1nano`).
# Upstream PR #32200 ("model : add Raon-1-nano support") is still open as of
# mainline b13044 and currently lacks embedded MTP (`blk.24.nextn.*`) loading
# (520 vs 497 tensors on KRAFTON's published `*_MTP.gguf` checkpoints).
# KRAFTON's official `krafton-ai/llama.cpp` (`raon-1-nano` branch, pinned to
# b66263588) includes full `raon1nano` + embedded MTP (`LLM_GRAPH_TYPE_DECODER_MTP`,
# commit 4d72ff0d4) plus multi-stream DFlash `target_hidden_size` support for
# Raon-1 Mini. Both Pandaking GPUs target gfx1201.
# Applies patches/krafton-raon1nano-hip-compat.patch (adds missing hip.h
# cudaStreamCaptureStatus/cudaStreamIsCapturing aliases and L2-coherent
# __ldcg(const float *) for ROCm 7.2).
# Output: rn_b11729_hip_llama.cpp.

param(
    [string]$Workspace = "L:\LAB\ai-local",
    [string]$RocmPath = "C:\Program Files\AMD\ROCm\7.2",
    [ValidateRange(1, 256)][int]$Parallel = 12
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "windows_llama_build_common.ps1")
$hipCompatPatch = Join-Path $PSScriptRoot "patches\krafton-raon1nano-hip-compat.patch"
Invoke-LlamaPinnedForkBuild `
    -Backend HIP `
    -Name "Raon-1 Nano (krafton-ai/llama.cpp)" `
    -RemoteUrl "https://github.com/krafton-ai/llama.cpp.git" `
    -FetchRef "refs/heads/raon-1-nano" `
    -ExpectedCommit "b6626358828007d0140d42399705b73bb7a6444b" `
    -FolderPrefix "rn_" `
    -PatchFiles @($hipCompatPatch) `
    -Workspace $Workspace `
    -RocmPath $RocmPath `
    -Parallel $Parallel
