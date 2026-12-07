# Windows / HIP (ROCm) build of TheTom TurboQuant KV-cache fork.
# Source is pinned to f7c3638e8 (2026-11-23, includes TQ3_1S AMD MMQ #413,
# dp4a decode #415, and TQ3_4S #416; mainline merge-base b10298); both Pandaking
# GPUs target gfx1201. The folder carries the fork's own build number (10943,
# as printed by `llama-server --version`), avoiding collisions with older pins
# sharing the b10298 merge base.
# Output: tq_b10943_hip_llama.cpp.

param(
    [string]$Workspace = "L:\LAB\ai-local",
    [string]$RocmPath = "C:\Program Files\AMD\ROCm\7.2",
    [ValidateRange(1, 256)][int]$Parallel = 12
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "windows_llama_build_common.ps1")
Invoke-LlamaPinnedForkBuild `
    -Backend HIP `
    -Name "TurboQuant KV-cache" `
    -RemoteUrl "https://github.com/TheTom/llama-cpp-turboquant.git" `
    -ExpectedCommit "f7c3638e83ff6ee2c8c1ccd7db642dbe2360eccf" `
    -FixedIdentity "b10943" `
    -FolderPrefix "tq_" `
    -Workspace $Workspace `
    -RocmPath $RocmPath `
    -Parallel $Parallel
