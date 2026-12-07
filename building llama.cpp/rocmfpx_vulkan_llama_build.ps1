# Windows / Vulkan build of the ROCmFPX fork of llama.cpp (ROCmFPX/ROCmFPX,
# formerly charlie12345/ROCmFPX): the only runtime that loads the ROCmFP4 /
# ROCmFPX weight formats (ggml types 100..111, e.g. kingjones777's
# Agnes-3.0-Flash-Preview-MTP-*-ROCmFP4-*.gguf; file_type 102 = Coherent,
# 106 = Strix Lean). Source is pinned to the fork's main commit 120141f1f
# (2026-10-17, PR #58 merged our RDNA4 MMQ fallback + gfx12 WMMA build guard,
# PR #31 fixed the Windows llama_lazy_reader::prefetch stub, PR #53 synced
# upstream through 2026-10-11, PR #55-#57 improved long-context QSA decode)
# so the Vulkan/HIP siblings are identical. No downstream patch is required.
# The folder carries the fork's own build number (12501, as printed by
# `llama-server --version`), not the mainline merge-base count.
# The experimental Vulkan cooperative-matrix path (GGML_VULKAN_ROCMFP4_COOPMAT,
# runtime env GGML_VK_ROCMFP4_COOPMAT) stays at the fork's default (OFF).
# Output: fpx_b12501_vulkan_llama.cpp.

param(
    [string]$Workspace = "L:\LAB\ai-local",
    [ValidateRange(1, 256)][int]$Parallel = 20
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "windows_llama_build_common.ps1")
Invoke-LlamaPinnedForkBuild `
    -Backend Vulkan `
    -Name "ROCmFPX" `
    -RemoteUrl "https://github.com/ROCmFPX/ROCmFPX.git" `
    -ExpectedCommit "120141f1f9da0a82bb109135c82cd173107fac25" `
    -FixedIdentity "b12501" `
    -FolderPrefix "fpx_" `
    -Workspace $Workspace `
    -ExtraCMakeArgs @("-DLLAMA_OPENSSL=OFF") `
    -Parallel $Parallel
