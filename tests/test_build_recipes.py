import os
from pathlib import Path
import shutil
import subprocess
import textwrap
import time

import pytest


ROOT = Path(__file__).resolve().parent.parent
COMMON_RECIPE = ROOT / "building llama.cpp" / "windows_llama_build_common.ps1"


def _common_recipe() -> str:
    return COMMON_RECIPE.read_text(encoding="utf-8")


def _pwsh() -> str:
    executable = shutil.which("pwsh")
    if executable is None:
        pytest.skip("PowerShell 7 is not installed on this runner")
    return executable


def _run_pwsh(
    script: str, *, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    process_env = os.environ.copy()
    process_env["AUTOTUNER_TEST_COMMON_RECIPE"] = str(COMMON_RECIPE)
    if env:
        process_env.update(env)
    return subprocess.run(
        [_pwsh(), "-NoProfile", "-Command", textwrap.dedent(script)],
        cwd=ROOT,
        env=process_env,
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )


def test_windows_hip_recipe_blocks_peer_copy_and_checks_decoded_text() -> None:
    common = _common_recipe()

    assert '"-DGGML_CUDA_NO_PEER_COPY=ON"' in common
    assert "GGML_CUDA_NO_PEER_COPY:BOOL=ON" in common
    assert "Test-HipMultiGpuSemanticOutput" in common
    assert "Resolve-HipSemanticValidationModel" in common
    assert "AUTOTUNER_HIP_VERIFY_MODEL" in common
    assert '"HIP_VISIBLE_DEVICES"] = "0,1"' in common
    assert '"--tensor-split", "0.667,0.333"' in common
    assert 'expected = "HIP MULTI GPU OK"' in common
    assert "assistantContent.Trim() -ne $expected" in common
    assert "Stop-ProcessTreeBounded" in common
    assert "Get-TaskTextBounded" in common


def test_windows_hip_recipe_keeps_actionable_warnings_and_consumed_flags() -> None:
    common = _common_recipe()

    # llama.cpp's Windows HIP path uses ROCm clang as C/C++ compilers and
    # GGML_HIP as the backend switch. CMAKE_HIP_COMPILER is ignored upstream
    # (CMake caches it as UNINITIALIZED), so do not pass the noisy dead option.
    assert '"-DCMAKE_C_COMPILER=$clang"' in common
    assert '"-DCMAKE_CXX_COMPILER=$clangxx"' in common
    assert "-DCMAKE_HIP_COMPILER=" not in common

    for contract in (
        '"-DGGML_HIP=ON"',
        '"-DGGML_VULKAN=OFF"',
        '"-DGPU_TARGETS=gfx1201"',
        '"-DGGML_HIP_GRAPHS=ON"',
        '"-DGGML_HIP_NO_VMM=ON"',
        '"-DGGML_HIP_RCCL=OFF"',
        '"-DGGML_CUDA_NO_PEER_COPY=ON"',
        '"-DGGML_CUDA_FA=ON"',
        '"-DGGML_CUDA_FA_ALL_QUANTS=ON"',
    ):
        assert contract in common

    # Keep upstream/compiler diagnostics visible. Third-party code must not
    # become release-blocking through a blanket Werror policy either.
    assert "LLAMA_ALL_WARNINGS=OFF" not in common
    assert "GGML_ALL_WARNINGS=OFF" not in common
    assert "-Werror" not in common
    assert "/WX" not in common


def test_process_cleanup_helper_terminates_a_nonterminating_child() -> None:
    started = time.monotonic()
    result = _run_pwsh(
        """
        . $env:AUTOTUNER_TEST_COMMON_RECIPE
        $startInfo = [Diagnostics.ProcessStartInfo]::new()
        $startInfo.FileName = (Get-Process -Id $PID).Path
        $startInfo.UseShellExecute = $false
        $startInfo.CreateNoWindow = $true
        $startInfo.RedirectStandardOutput = $true
        $startInfo.RedirectStandardError = $true
        foreach ($argument in @("-NoProfile", "-Command", "Start-Sleep -Seconds 300")) {
            [void]$startInfo.ArgumentList.Add($argument)
        }
        $process = [Diagnostics.Process]::new()
        $process.StartInfo = $startInfo
        if (-not $process.Start()) { throw "child did not start" }
        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        try {
            Stop-ProcessTreeBounded -Process $process -TimeoutMilliseconds 5000
            [void](Get-TaskTextBounded -Task $stdoutTask -TimeoutMilliseconds 5000)
            [void](Get-TaskTextBounded -Task $stderrTask -TimeoutMilliseconds 5000)
            if (-not $process.HasExited) { throw "child is still running" }
        } finally {
            if (-not $process.HasExited) { $process.Kill($true) }
            $process.Dispose()
        }
        "bounded cleanup OK"
        """
    )
    elapsed = time.monotonic() - started

    assert result.returncode == 0, result.stdout + result.stderr
    assert "bounded cleanup OK" in result.stdout
    assert elapsed < 20


def test_failed_clone_cleans_every_pre_promotion_staging_tree(tmp_path: Path) -> None:
    result = _run_pwsh(
        """
        . $env:AUTOTUNER_TEST_COMMON_RECIPE
        function global:git {
            $rows = @($args)
            if ($rows -contains "ls-remote") {
                $global:LASTEXITCODE = 0
                return "1111111111111111111111111111111111111111`trefs/tags/v0.3.0"
            }
            if ($rows -contains "clone") {
                $destination = [string]$rows[-1]
                New-Item -ItemType Directory -Force -Path $destination | Out-Null
                $global:LASTEXITCODE = 23
                return
            }
            throw "unexpected mocked git call: $($rows -join ' ')"
        }

        $workspace = $env:AUTOTUNER_TEST_WORKSPACE
        $cases = @(
            { Invoke-LlamaPrereleaseBuild -Backend HIP -Tag b1234 -Workspace $workspace },
            { Invoke-LlamaStableBuild -Backend HIP -Tag v0.3.0 -Workspace $workspace },
            {
                Invoke-LlamaPinnedForkBuild `
                    -Backend HIP `
                    -Name "synthetic fork" `
                    -RemoteUrl "https://invalid.example/repo.git" `
                    -ExpectedCommit "2222222222222222222222222222222222222222" `
                    -FolderPrefix "synthetic_" `
                    -Workspace $workspace
            }
        )
        foreach ($case in $cases) {
            try {
                & $case
                throw "synthetic clone unexpectedly succeeded"
            } catch {
                if ($_.Exception.Message -notlike "*failed with exit code 23*") {
                    throw
                }
            }
            $leftovers = @(Get-ChildItem $workspace -Directory -Filter "_tmp_*")
            if ($leftovers.Count -ne 0) {
                throw "staging tree leaked: $($leftovers.FullName -join ', ')"
            }
        }
        "staging cleanup OK"
        """,
        env={"AUTOTUNER_TEST_WORKSPACE": str(tmp_path)},
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "staging cleanup OK" in result.stdout


@pytest.mark.parametrize("modern", [False, True])
def test_flash_attention_options_follow_checked_out_source(tmp_path, modern) -> None:
    ggml = tmp_path / "ggml"
    ggml.mkdir()
    (ggml / "CMakeLists.txt").write_text(
        'set (GGML_CUDA_FA_QUANTS "q8_0-q8_0" CACHE STRING "quants")'
        if modern
        else 'option(GGML_CUDA_FA_ALL_QUANTS "all" OFF)',
        encoding="utf-8",
    )
    result = _run_pwsh(
        """
        . $env:AUTOTUNER_TEST_COMMON_RECIPE
        Get-LlamaFlashAttentionArgs -Repo $env:AUTOTUNER_TEST_WORKSPACE
        """,
        env={"AUTOTUNER_TEST_WORKSPACE": str(tmp_path)},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    args = result.stdout.splitlines()
    assert args == (
        ["-UGGML_CUDA_FA_ALL_QUANTS", "-DGGML_CUDA_FA_QUANTS=all"]
        if modern
        else ["-DGGML_CUDA_FA_ALL_QUANTS=ON"]
    )


def test_stable_recipe_accepts_prefixed_and_unprefixed_exact_tags() -> None:
    common = _common_recipe()

    assert "$remoteTag = $Tag" in common
    assert '$alternateTag = if ($Tag.StartsWith("v"))' in common
    assert "git clone --branch $remoteTag --single-branch" in common
    assert "Checkout is not the requested exact stable tag $remoteTag" in common


def test_all_windows_powershell_recipes_parse_cleanly() -> None:
    recipes_dir = ROOT / "building llama.cpp"
    ps1_files = sorted(recipes_dir.glob("*.ps1"))
    assert len(ps1_files) >= 15
    result = _run_pwsh(
        """
        $dir = Split-Path -Parent $env:AUTOTUNER_TEST_COMMON_RECIPE
        $files = Get-ChildItem -LiteralPath $dir -Filter "*.ps1" | Sort-Object Name
        foreach ($f in $files) {
            $null = [scriptblock]::Create((Get-Content -LiteralPath $f.FullName -Raw))
        }
        "Parsed $($files.Count) scripts OK"
        """
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"Parsed {len(ps1_files)} scripts OK" in result.stdout


def test_ui_build_detects_b12451_llama_chat_cmake_layout(tmp_path: Path) -> None:
    (tmp_path / "ui" / "apps" / "chat").mkdir(parents=True)
    (tmp_path / "ui" / "apps" / "chat" / "package.json").write_text(
        "{}", encoding="utf-8"
    )
    (tmp_path / "scripts").mkdir(parents=True)
    (tmp_path / "scripts" / "ui-assets.cmake").write_text("# cmake", encoding="utf-8")
    result = _run_pwsh(
        """
        . $env:AUTOTUNER_TEST_COMMON_RECIPE
        function global:Assert-CommandAvailable { param([string]$Name) }
        $out = Invoke-LlamaUiBuild -Repo $env:AUTOTUNER_TEST_WORKSPACE -Enabled $true
        "RESULT=$out"
        """,
        env={"AUTOTUNER_TEST_WORKSPACE": str(tmp_path)},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "RESULT=OFF" in result.stdout
    assert "Letting CMake build Llama Chat" in result.stdout


def test_select_hip_msvc_toolset_probes_newest_first(tmp_path: Path) -> None:
    msvc_root = tmp_path / "VC" / "Tools" / "MSVC"
    for ver in ("14.44.35207", "14.50.35717", "14.53.36930"):
        (msvc_root / ver / "include").mkdir(parents=True)
    result = _run_pwsh(
        """
        . $env:AUTOTUNER_TEST_COMMON_RECIPE
        $vs = $env:AUTOTUNER_TEST_WORKSPACE
        $env:VCToolsInstallDir = "$vs\\VC\\Tools\\MSVC\\14.53.36930\\"
        $env:INCLUDE = "$vs\\VC\\Tools\\MSVC\\14.53.36930\\include;C:\\sdk"
        function global:mock_clangxx {
            if ($env:INCLUDE -like "*14.50.35717*") {
                $global:LASTEXITCODE = 0
            } else {
                $global:LASTEXITCODE = 1
            }
        }
        $picked = Select-HipMsvcToolset -VsPath $vs -ClangXX "mock_clangxx"
        "PICKED=$picked"
        "RESTORED_VC=$env:VCToolsInstallDir"
        """,
        env={"AUTOTUNER_TEST_WORKSPACE": str(tmp_path)},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "14.50.35717" in result.stdout
    assert "14.53.36930\\" in result.stdout


def test_latest_prerelease_tag_prefers_published_github_releases_over_raw_tags() -> None:
    result = _run_pwsh(
        """
        . $env:AUTOTUNER_TEST_COMMON_RECIPE
        function global:Get-LlamaGitHubApiJson {
            param([string]$Endpoint, [switch]$AllowNotFound)
            if ($Endpoint -like "repos/ggml-org/llama.cpp/releases?per_page=*") {
                return @(
                    [PSCustomObject]@{ tag_name = "b12902"; draft = $true; prerelease = $true },
                    [PSCustomObject]@{ tag_name = "b12900"; draft = $false; prerelease = $true },
                    [PSCustomObject]@{ tag_name = "b12898"; draft = $false; prerelease = $true },
                    [PSCustomObject]@{ tag_name = "v1.1.0"; draft = $false; prerelease = $false }
                )
            }
            throw "unexpected endpoint: $Endpoint"
        }
        function global:git {
            $global:LASTEXITCODE = 0
            return @(
                "441d0459869d534e94919e61c2193b4b7e8ef4a4`trefs/tags/b12900",
                "386e41466bcb547203abdbf700a3bab45c7a2067`trefs/tags/b12902"
            )
        }
        "TAG=" + (Get-LatestLlamaPrereleaseTag)
        """
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "TAG=b12900" in result.stdout


def test_latest_stable_tag_prefers_releases_latest_endpoint() -> None:
    result = _run_pwsh(
        """
        . $env:AUTOTUNER_TEST_COMMON_RECIPE
        function global:Get-LlamaGitHubApiJson {
            param([string]$Endpoint, [switch]$AllowNotFound)
            if ($Endpoint -eq "repos/ggml-org/llama.cpp/releases/latest") {
                return [PSCustomObject]@{ tag_name = "v1.1.0"; draft = $false; prerelease = $false }
            }
            throw "unexpected endpoint: $Endpoint"
        }
        "STABLE=" + (Get-LatestStableSemanticTag)
        """
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "STABLE=v1.1.0" in result.stdout


def test_cuda_setup_targets_published_prerelease_by_default() -> None:
    cuda = (ROOT / "building llama.cpp" / "setup_llamacpp_cuda.ps1").read_text(
        encoding="utf-8-sig"
    )
    assert '[string]$Tag = "latest"' in cuda
    assert "Get-LatestPublishedLlamaPrereleaseTag" in cuda
    assert "Test-PublishedLlamaPrereleaseTag" in cuda
    assert "-DLLAMA_CURL=OFF" not in cuda
    assert "GGML_CUDA_FA_QUANTS" in cuda
    assert "-DGGML_FMA=ON" not in cuda
    assert "-DGGML_F16C=ON" not in cuda


def test_turboquant_cuda_setup_guards_legacy_curl_and_flash_attn_quants() -> None:
    tq = (ROOT / "building llama.cpp" / "setup_llamacpp_turboquant_cuda.ps1").read_text(
        encoding="utf-8-sig"
    )
    assert "GGML_CUDA_FA_QUANTS" in tq
    assert "option\\s*\\(\\s*LLAMA_CURL\\b" in tq
    assert "-DGGML_FMA=ON" not in tq
    assert "-DGGML_F16C=ON" not in tq


def test_hip_openssl_check_allows_explicit_llama_openssl_off() -> None:
    common = _common_recipe()
    assert "$openSslExplicitlyDisabled = $cacheText -match '(?m)^LLAMA_OPENSSL:BOOL=OFF\\s*$'" in common
    assert '$ExtraCMakeArgs -contains "-DLLAMA_OPENSSL=OFF"' in common
    assert ".autotuner-spirv-commit" in common


def test_ubuntu_diffusion_shell_recipe_passes_bash_syntax_check() -> None:
    if os.name == "nt":
        # Prefer Git Bash on Windows; avoid invoking System32's WSL launcher
        # which can hang or reject Windows drive paths on headless runners.
        candidates = [
            Path(r"C:\Program Files\Git\bin\bash.exe"),
            Path(r"C:\Program Files\Git\usr\bin\bash.exe"),
        ]
        bash = next((str(p) for p in candidates if p.is_file()), None)
    else:
        bash = shutil.which("bash")
    if bash is None:
        pytest.skip("native bash is not installed on this runner")
    script = ROOT / "building llama.cpp" / "diffusion_vulkan_llama_build_ubuntu.sh"
    res = subprocess.run(
        [bash, "-n", str(script)],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert res.returncode == 0, res.stdout + res.stderr


def test_stale_vulkan_cache_detection_covers_missing_and_side_by_side_sdks(
    tmp_path: Path,
) -> None:
    old_sdk = tmp_path / "VulkanSDK" / "1.4.341.1"
    new_sdk = tmp_path / "VulkanSDK" / "1.4.363.0"
    external_spirv = tmp_path / "SPIRV-Headers" / "install" / "share" / "cmake" / "SPIRV-Headers"
    for sdk in (old_sdk, new_sdk):
        (sdk / "Bin").mkdir(parents=True)
        (sdk / "Include").mkdir(parents=True)
        (sdk / "Lib").mkdir(parents=True)
        (sdk / "Bin" / "glslc.exe").write_bytes(b"")
        (sdk / "Bin" / "glslangValidator.exe").write_bytes(b"")
        (sdk / "Lib" / "vulkan-1.lib").write_bytes(b"")
    external_spirv.mkdir(parents=True)

    # Case 1: Cache points to deleted SDK path and deleted SPIRV-Headers_DIR.
    missing_build = tmp_path / "build_missing"
    missing_build.mkdir()
    missing_sdk = (tmp_path / "VulkanSDK" / "1.4.300.0").as_posix()
    (missing_build / "CMakeCache.txt").write_text(
        "\n".join(
            [
                f"Vulkan_INCLUDE_DIR:PATH={missing_sdk}/include",
                f"Vulkan_LIBRARY:FILEPATH={missing_sdk}/Lib/vulkan-1.lib",
                f"Vulkan_GLSLC_EXECUTABLE:FILEPATH={missing_sdk}/Bin/glslc.exe",
                f"SPIRV-Headers_DIR:PATH={missing_sdk}/Lib/cmake/SPIRV-Headers",
            ]
        ),
        encoding="utf-8",
    )

    # Case 2: Old SDK still exists on disk side-by-side with active new SDK.
    side_by_side_build = tmp_path / "build_side_by_side"
    side_by_side_build.mkdir()
    old_posix = old_sdk.as_posix()
    (side_by_side_build / "CMakeCache.txt").write_text(
        "\n".join(
            [
                f"Vulkan_INCLUDE_DIR:PATH={old_posix}/Include",
                f"Vulkan_LIBRARY:FILEPATH={old_posix}/Lib/vulkan-1.lib",
                f"Vulkan_GLSLC_EXECUTABLE:FILEPATH={old_posix}/Bin/glslc.exe",
                f"SPIRV-Headers_DIR:PATH={external_spirv.as_posix()}",
            ]
        ),
        encoding="utf-8",
    )

    # Case 3: Cache matches active new SDK with external SPIRV-Headers.
    clean_build = tmp_path / "build_clean"
    clean_build.mkdir()
    new_posix = new_sdk.as_posix()
    (clean_build / "CMakeCache.txt").write_text(
        "\n".join(
            [
                f"Vulkan_INCLUDE_DIR:PATH={new_posix}/Include",
                f"Vulkan_LIBRARY:FILEPATH={new_posix}/Lib/vulkan-1.lib",
                f"Vulkan_GLSLC_EXECUTABLE:FILEPATH={new_posix}/Bin/glslc.exe",
                f"Vulkan_GLSLANG_VALIDATOR_EXECUTABLE:FILEPATH={new_posix}/Bin/glslangValidator.exe",
                f"SPIRV-Headers_DIR:PATH={external_spirv.as_posix()}",
            ]
        ),
        encoding="utf-8",
    )

    result = _run_pwsh(
        """
        . $env:AUTOTUNER_TEST_COMMON_RECIPE
        $root = $env:AUTOTUNER_TEST_WORKSPACE
        $newSdk = Join-Path $root "VulkanSDK\\1.4.363.0"
        $newGlslc = Join-Path $newSdk "Bin\\glslc.exe"

        $missing = @(Get-StaleVulkanCacheReasons -BuildDir (Join-Path $root "build_missing") -VulkanSdk $newSdk -GlslcPath $newGlslc)
        $sideBySide = @(Get-StaleVulkanCacheReasons -BuildDir (Join-Path $root "build_side_by_side") -VulkanSdk $newSdk -GlslcPath $newGlslc)
        $clean = @(Get-StaleVulkanCacheReasons -BuildDir (Join-Path $root "build_clean") -VulkanSdk $newSdk -GlslcPath $newGlslc)

        "MISSING_COUNT=$($missing.Count)"
        "MISSING_JOIN=$($missing -join ' | ')"
        "SBS_COUNT=$($sideBySide.Count)"
        "SBS_JOIN=$($sideBySide -join ' | ')"
        "CLEAN_COUNT=$($clean.Count)"
        """,
        env={"AUTOTUNER_TEST_WORKSPACE": str(tmp_path)},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "MISSING_COUNT=4" in result.stdout
    assert "SPIRV-Headers_DIR points to missing path" in result.stdout
    assert "SBS_COUNT=3" in result.stdout
    assert "does not match active glslc" in result.stdout
    assert "is outside active VULKAN_SDK" in result.stdout
    assert "CLEAN_COUNT=0" in result.stdout


def test_reset_stale_vulkan_shader_build_state_clears_only_shader_artifacts(
    tmp_path: Path,
) -> None:
    vk_dir = tmp_path / "ggml" / "src" / "ggml-vulkan"
    (vk_dir / "vulkan-shaders-gen-prefix" / "src").mkdir(parents=True)
    (vk_dir / "vulkan-shaders-gen-prefix" / "src" / "CMakeCache.txt").write_text(
        "old", encoding="utf-8"
    )
    (vk_dir / "vulkan-shaders.spv").mkdir()
    (vk_dir / "vulkan-shaders.spv" / "add.spv").write_bytes(b"spv")
    (vk_dir / "ggml-vulkan-shaders.hpp").write_text("// old", encoding="utf-8")
    (vk_dir / "ggml-vulkan-shader-variants.cpp").write_text("// old", encoding="utf-8")
    (vk_dir / "ggml-vulkan-shader-sources.cpp").write_text("// old", encoding="utf-8")
    (vk_dir / "shaderc-toolchain.cmake").write_text("# old", encoding="utf-8")
    (vk_dir / "gen").mkdir()
    (vk_dir / "gen" / "CMakeCache.txt").write_text("old", encoding="utf-8")
    (vk_dir / "add.comp.cpp").write_text("// old", encoding="utf-8")
    (vk_dir / "add.comp.cpp.d").write_text("dep", encoding="utf-8")
    (vk_dir / "keep_me.txt").write_text("keep", encoding="utf-8")
    (tmp_path / "Release").mkdir()
    (tmp_path / "Release" / "vulkan-shaders-gen.exe").write_bytes(b"exe")
    (tmp_path / "Release" / "other.txt").write_text("keep", encoding="utf-8")

    result = _run_pwsh(
        """
        . $env:AUTOTUNER_TEST_COMMON_RECIPE
        Reset-StaleVulkanShaderBuildState -BuildDir $env:AUTOTUNER_TEST_WORKSPACE
        "RESET_OK"
        """,
        env={"AUTOTUNER_TEST_WORKSPACE": str(tmp_path)},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "RESET_OK" in result.stdout
    assert not (vk_dir / "vulkan-shaders-gen-prefix").exists()
    assert not (vk_dir / "vulkan-shaders.spv").exists()
    assert not (vk_dir / "ggml-vulkan-shaders.hpp").exists()
    assert not (vk_dir / "ggml-vulkan-shader-variants.cpp").exists()
    assert not (vk_dir / "ggml-vulkan-shader-sources.cpp").exists()
    assert not (vk_dir / "shaderc-toolchain.cmake").exists()
    assert not (vk_dir / "gen").exists()
    assert not (vk_dir / "add.comp.cpp").exists()
    assert not (vk_dir / "add.comp.cpp.d").exists()
    assert not (tmp_path / "Release" / "vulkan-shaders-gen.exe").exists()
    assert (vk_dir / "keep_me.txt").is_file()
    assert (tmp_path / "Release" / "other.txt").is_file()


def test_resolve_vulkan_sdk_environment_validates_missing_sdk_and_contracts(
    tmp_path: Path,
) -> None:
    missing_sdk = tmp_path / "VulkanSDK" / "missing"
    result = _run_pwsh(
        """
        . $env:AUTOTUNER_TEST_COMMON_RECIPE
        try {
            Resolve-VulkanSdkEnvironment
            throw "expected missing VULKAN_SDK to fail"
        } catch {
            if ($_.Exception.Message -notlike "VULKAN_SDK points to a missing directory:*") {
                throw
            }
            "MISSING_SDK_CAUGHT"
        }
        """,
        env={"VULKAN_SDK": str(missing_sdk)},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "MISSING_SDK_CAUGHT" in result.stdout

    common = _common_recipe()
    voicelab = (
        ROOT / "building llama.cpp" / "voicelab_voxcpm2_vulkan_build.ps1"
    ).read_text(encoding="utf-8")
    for text in (common, voicelab):
        assert "Resolve-VulkanSdkEnvironment" in text
        assert "Get-StaleVulkanCacheReasons" in text
        assert "Reset-StaleVulkanShaderBuildState" in text
        assert "--fresh" in text
    assert 'git -C $tmp cat-file -e "${ExpectedCommit}^{commit}"' in common
    assert "git -C $tmp fetch origin $ExpectedCommit --force" in common
    assert common.count("ggml-vulkan-codegen.cpp") == 1
    assert "GGML_VULKAN_CODEGEN:BOOL=OFF" in common
    assert "shaderc_combined.lib" in common
    # Ensure Invoke-LlamaCMakeBuild never references Test-LlamaBuildOutput's $server variable.
    cmake_fn = common.split("function Invoke-LlamaCMakeBuild", 1)[1].split(
        "function Get-WindowsOpenSslArgs", 1
    )[0]
    assert "$server" not in cmake_fn
