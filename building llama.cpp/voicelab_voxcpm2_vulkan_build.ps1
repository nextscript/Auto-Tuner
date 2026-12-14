# Legacy Voice Lab (tc-mb/llama.cpp-omni) Vulkan build for VoxCPM2.
# Note: mainline llama.cpp b12531+ (PR #32443) also includes native VoxCPM2
# support in llama-tts / llama-server (/tts) via voxcpm2_gen / voxcpm2_spkenc.
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'windows_llama_build_common.ps1')
$src = 'L:/LAB/ai-local/voicelab_llama.cpp-omni'
if (!(Test-Path "$src/CMakeLists.txt")) { throw 'Clone tc-mb/llama.cpp-omni into the dedicated Voice Lab directory first.' }
$vulkan = Resolve-VulkanSdkEnvironment
$build = Join-Path $src 'build-voicelab'
$freshArgs = @()
$staleVulkanReasons = @(Get-StaleVulkanCacheReasons -BuildDir $build -VulkanSdk $vulkan.VulkanSdk -GlslcPath $vulkan.GlslcPath)
if ($staleVulkanReasons.Count -gt 0) {
    Write-Warning "Stale Vulkan CMake cache detected in ${build}: $($staleVulkanReasons -join '; '). Reconfiguring with --fresh and resetting vulkan-shaders-gen."
    Reset-StaleVulkanShaderBuildState -BuildDir $build
    $freshArgs = @('--fresh')
}
& cmake @freshArgs -S $src -B $build -G 'Visual Studio 18 2026' -A x64 -DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=OFF -DGGML_CCACHE=OFF -DLLAMA_OPENSSL=OFF
if ($LASTEXITCODE) { throw 'VoxCPM configure failed' }
$postStaleReasons = @(Get-StaleVulkanCacheReasons -BuildDir $build -VulkanSdk $vulkan.VulkanSdk -GlslcPath $vulkan.GlslcPath)
if ($postStaleReasons.Count -gt 0) {
    throw "VoxCPM configure did not bind to the active Vulkan SDK: $($postStaleReasons -join '; ')"
}
& cmake --build $build --config Release --parallel 20 --target voxcpm2-cli llama-tts-server
if ($LASTEXITCODE) { throw 'VoxCPM build failed' }
