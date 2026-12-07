# Windows / HIP (ROCm) build of SenseNova-Loop PR #32588 (`sensenova_loop`).
# Upstream PR #32588 ("model : add SenseNova Loop support") is still open as of
# mainline b13044. Source is pinned to the reviewed PR head b7146929e
# (2026-12-06); both Pandaking GPUs target gfx1201.
# Output: sn_bNNNN_hip_llama.cpp.

param(
    [string]$Workspace = "L:\LAB\ai-local",
    [string]$RocmPath = "C:\Program Files\AMD\ROCm\7.2",
    [ValidateRange(1, 256)][int]$Parallel = 12
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "windows_llama_build_common.ps1")
Invoke-LlamaPinnedForkBuild `
    -Backend HIP `
    -Name "SenseNova-Loop PR #32588" `
    -RemoteUrl "https://github.com/ggml-org/llama.cpp.git" `
    -FetchRef "pull/32588/head" `
    -ExpectedCommit "b7146929e8d33336bd647fb71c8a993b0e2a84b2" `
    -FolderPrefix "sn_" `
    -Workspace $Workspace `
    -RocmPath $RocmPath `
    -Parallel $Parallel
