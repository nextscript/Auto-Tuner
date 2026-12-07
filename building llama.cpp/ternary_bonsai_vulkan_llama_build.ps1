# Windows / Vulkan build of PrismML Ternary/Bonsai (branch prism).
# Source is pinned to the fork release tag prism-b12303-ba8becb (2026-12-04,
# Ternary-Bonsai-2 PTQ1_0 + PQ2_0 kernels with upstream syncs) so the
# Vulkan/HIP siblings are identical. The folder carries the fork's own build
# number (12303, as printed by `llama-server --version`), not the mainline
# merge-base count.
# Output: 2b_b12303_vulkan_llama.cpp.

param(
    [string]$Workspace = "L:\LAB\ai-local",
    [ValidateRange(1, 256)][int]$Parallel = 20
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "windows_llama_build_common.ps1")
Invoke-LlamaPinnedForkBuild `
    -Backend Vulkan `
    -Name "PrismML Ternary/Bonsai" `
    -RemoteUrl "https://github.com/PrismML-Eng/llama.cpp.git" `
    -ExpectedCommit "ba8becbe83fc7026ead9775f9f9696b576f64417" `
    -FixedIdentity "b12303" `
    -FolderPrefix "2b_" `
    -Workspace $Workspace `
    -ExtraCMakeArgs @("-DLLAMA_OPENSSL=OFF") `
    -Parallel $Parallel
