# Windows / Vulkan build of Aleph Alpha's Kolibri-1.1 / Bienenelfe-1.1 PR fork.
# Upstream PR #32891 ("model : add Kolibri-1.1 support", hirschsn:sh/kolibri-1.1)
# is still open as of mainline b13122. Mainline b11709+ (PR #30673) only loads
# Kolibri-1 and fails on Bienenelfe-1.1 / Kolibri-1.1 GGUFs with:
#   check_tensor_dims: tensor 'blk.0.ffn_gate_inp.weight' not found
# because Kolibri-1.1 adds a 2-layer dense FFN prefix (`leading_dense_block_count`),
# cross-layer K/V sharing (`kv_source_map`), NVFP4 QAT rounding (`GGML_OP_ROUND_NVFP4`),
# and sparse lightning-indexer attention in full-attention layers.
# Pinned to hirschsn/llama.cpp commit 37cd00f7c (branch sh/kolibri-1.1).
# Vulkan and HIP siblings share this exact commit.
# Output: k11_bNNNN_vulkan_llama.cpp.

param(
    [string]$Workspace = "L:\LAB\ai-local",
    [ValidateRange(1, 256)][int]$Parallel = 20
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "windows_llama_build_common.ps1")
Invoke-LlamaPinnedForkBuild `
    -Backend Vulkan `
    -Name "Kolibri-1.1 / Bienenelfe-1.1 (hirschsn/llama.cpp PR #32891)" `
    -RemoteUrl "https://github.com/hirschsn/llama.cpp.git" `
    -FetchRef "refs/heads/sh/kolibri-1.1" `
    -ExpectedCommit "37cd00f7c9783b70599c2513d22732c325e84205" `
    -FolderPrefix "k11_" `
    -Workspace $Workspace `
    -Parallel $Parallel
