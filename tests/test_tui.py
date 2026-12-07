"""Focused tests for AutoTuner's dependency-free terminal UI."""

from __future__ import annotations

import os
import types
from pathlib import Path

import pytest

import auto_tuner
from autotuner_version import VERSION
from hardware import GPUInfo, SystemInfo
from scanner import ModelEntry


def _entry(*, name: str = "Example-MTP", draft: bool = False) -> ModelEntry:
    return ModelEntry(
        path=Path("example.gguf"),
        name=name,
        group="Examples",
        size_bytes=1024,
        draft=Path("draft.gguf") if draft else None,
    )


def test_banner_and_version_are_shared(capsys) -> None:
    auto_tuner._configure_renderer(auto_tuner._parse_args(["--plain"]))
    auto_tuner._print_banner()
    assert f"AutoTuner v{VERSION}" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exited:
        auto_tuner.main(["--version"])
    assert exited.value.code == 0
    assert f"AutoTuner v{VERSION}" in capsys.readouterr().out


def test_plain_help_is_ascii_and_documents_passthrough(capsys) -> None:
    with pytest.raises(SystemExit) as exited:
        auto_tuner._parse_args(["--plain", "--help"])
    assert exited.value.code == 0
    output = capsys.readouterr().out
    assert output.isascii()
    assert "arguments after --" in output


def test_parser_supports_tui_options_and_real_passthrough() -> None:
    args = auto_tuner._parse_args(
        [
            "--model",
            "Example",
            "--mode",
            "coding",
            "--cache-ram-mib",
            "4096",
            "--debug-category",
            "config",
            "--ocr-input",
            "document.pdf",
            "--ocr-output",
            "results",
            "--ocr-pages",
            "1-3,5",
            "--ocr-dpi",
            "300",
            "--ocr-max-tokens",
            "8192",
            "--plain",
            "--non-interactive",
            "--",
            "--threads",
            "8",
        ]
    )
    assert args.mode == "coding"
    assert args.cache_ram_mib == 4096
    assert args.debug_category == ["config"]
    assert args.ocr_input == ["document.pdf"]
    assert args.ocr_output == "results"
    assert args.ocr_pages == "1-3,5"
    assert args.ocr_dpi == 300
    assert args.ocr_max_tokens == 8192
    assert args.plain and args.non_interactive
    assert args.passthrough == ["--threads", "8"]
    assert auto_tuner._parse_args([]).cache_ram_mib is None
    assert auto_tuner._server_was_explicit(["--server", "custom"])
    assert auto_tuner._server_was_explicit(["--server=custom"])
    assert not auto_tuner._server_was_explicit(["--", "--server", "custom"])


def test_mode_and_cache_defaults_share_gui_settings(monkeypatch) -> None:
    monkeypatch.setattr(auto_tuner.app_settings, "get_mode", lambda: "coding")
    monkeypatch.setattr(
        auto_tuner.app_settings, "get_prompt_cache_ram_mib", lambda: 3072
    )
    args = auto_tuner._parse_args([])
    assert auto_tuner._effective_mode(args) == "coding"
    assert auto_tuner._effective_prompt_cache_mib(args) == 3072
    args = auto_tuner._parse_args(["--mode", "chat", "--cache-ram-mib", "512"])
    assert auto_tuner._effective_mode(args) == "chat"
    assert auto_tuner._effective_prompt_cache_mib(args) == 512


def test_plain_renderer_is_ascii_and_compact(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        auto_tuner.shutil,
        "get_terminal_size",
        lambda fallback=(80, 24): os.terminal_size((30, 24)),
    )
    auto_tuner._configure_renderer(auto_tuner._parse_args(["--plain"]))
    entry = _entry(name="Long 模型 name with a very long suffix")
    auto_tuner._print_banner()
    auto_tuner._print_menu({"Very Long Group": [entry]})
    system = SystemInfo(
        os_name="Test — OS",
        cpu_name="CPU 模型",
        cpu_cores_physical=1,
        cpu_cores_logical=2,
        total_ram_gb=8,
        free_ram_gb=4,
        ignored_gpus=[
            GPUInfo(
                index=1, name="Ignored ⚠", vendor="AMD", total_vram_mb=1, free_vram_mb=1
            )
        ],
    )
    auto_tuner._print_system(system)
    output = capsys.readouterr().out
    assert output.isascii()
    assert all(len(line) <= 30 for line in output.splitlines())
    assert "..." in output


def test_windows_ansi_gate_and_cp65001(monkeypatch) -> None:
    class Stream:
        encoding = "cp65001"

        def isatty(self):
            return True

    monkeypatch.setattr(auto_tuner.sys, "stdout", Stream())
    monkeypatch.setattr(auto_tuner.os, "name", "nt")
    monkeypatch.setattr(auto_tuner, "_windows_vt_enabled", lambda: False)
    renderer = auto_tuner._TerminalRenderer()
    assert not renderer.plain
    assert not renderer.color


def test_non_interactive_features_include_embedded_mtp() -> None:
    model = _entry()
    model.mmproj = Path("vision.gguf")
    model.metadata["tokenizer.chat_template"] = "<think>"
    vision, draft, thinking, ngram, effective = auto_tuner._ask_interactive_features(
        model, None, Path("settings"), non_interactive=True, draft_available=True
    )
    assert vision and draft and thinking and ngram
    assert effective is None


def test_non_interactive_ngram_can_be_disabled() -> None:
    model = _entry()
    _vision, _draft, _thinking, ngram, _effective = (
        auto_tuner._ask_interactive_features(
            model,
            None,
            Path("settings"),
            non_interactive=True,
            disable_ngram=True,
        )
    )
    assert not ngram


def test_disabled_thinking_skips_interactive_prompt(monkeypatch) -> None:
    model = _entry()
    model.metadata["tokenizer.chat_template"] = "<think>"
    monkeypatch.setattr(
        auto_tuner, "_confirm", lambda *_args, **_kwargs: pytest.fail("must not prompt")
    )
    _vision, _draft, thinking, ngram, _effective = auto_tuner._ask_interactive_features(
        model,
        None,
        Path("settings"),
        force_ngram=True,
        draft_available=False,
        thinking_available=False,
    )
    assert not thinking
    assert ngram


def test_non_interactive_without_model_does_not_probe_hardware(monkeypatch) -> None:
    monkeypatch.setattr(
        auto_tuner, "detect_system", lambda: pytest.fail("must not run")
    )
    assert auto_tuner.main(["--non-interactive", "--plain"]) == 2


def test_diagnose_skips_irrelevant_fork_discovery(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        auto_tuner,
        "_discover_llama_forks",
        lambda: pytest.fail("diagnostics do not need a server fork"),
    )
    monkeypatch.setattr(
        auto_tuner,
        "detect_system",
        lambda *_: SystemInfo(
            os_name="Test",
            cpu_name="CPU",
            cpu_cores_physical=1,
            cpu_cores_logical=1,
            total_ram_gb=8,
            free_ram_gb=8,
        ),
    )
    monkeypatch.setattr(auto_tuner, "scan_models", lambda _: [])
    assert (
        auto_tuner.main(["--diagnose", "--models-path", str(tmp_path), "--plain"]) == 2
    )


def test_noninteractive_and_yes_never_call_confirm(monkeypatch, tmp_path) -> None:
    entry = _entry(name="Only")
    profile = types.SimpleNamespace(
        draft_max=0,
        display_name="Default",
        source_file="",
        notes="",
        runner="",
        server_binary="",
        performance_target="",
    )
    system = SystemInfo(
        os_name="Test",
        cpu_name="CPU",
        cpu_cores_physical=1,
        cpu_cores_logical=1,
        total_ram_gb=8,
        free_ram_gb=8,
    )
    monkeypatch.setattr(auto_tuner, "_discover_llama_forks", lambda: [])
    monkeypatch.setattr(auto_tuner, "detect_system", lambda *_: system)
    monkeypatch.setattr(auto_tuner, "scan_models", lambda _: [entry])
    monkeypatch.setattr(auto_tuner, "load_profiles", lambda _: [profile])
    monkeypatch.setattr(auto_tuner, "match_profile", lambda *_: profile)
    monkeypatch.setattr(
        auto_tuner,
        "compute_config",
        lambda *a, **k: types.SimpleNamespace(
            full_offload=False,
            ngl=0,
            performance_target=types.SimpleNamespace(name="balanced"),
            ctx=1024,
            cache_k="q8_0",
            cache_v="q8_0",
            threads=1,
            batch_threads=1,
            batch=1,
            ubatch=1,
            flash_attn=False,
            mlock=False,
            no_mmap=False,
            numa=None,
            no_context_shift=False,
            tensor_split=None,
            main_gpu=None,
            sampling={},
            estimated_model_vram_gb=0,
            estimated_model_ram_gb=0,
            vision_vram_gb=0,
            vision_ram_gb=0,
            draft_vram_gb=0,
            unified_memory=False,
            runtime_vram_overhead_gb=0,
            batch_vram_overhead_gb=0,
            recurrent_state_vram_gb=0,
            recurrent_state_ram_gb=0,
            estimated_kv_gb=0,
            prompt_cache_ram_gb=0,
            env_overrides={},
        ),
    )
    monkeypatch.setattr(auto_tuner, "_resolve_server_binary", lambda _: "server")
    monkeypatch.setattr(
        auto_tuner, "prepare_command_for_binary", lambda command: (command, [])
    )
    monkeypatch.setattr(auto_tuner, "build_command", lambda **_: ["server"])
    monkeypatch.setattr(auto_tuner, "launch", lambda *a, **k: 0)
    monkeypatch.setattr(
        auto_tuner, "_confirm", lambda *a, **k: pytest.fail("must not prompt")
    )
    for flag in ("--non-interactive", "--yes"):
        assert (
            auto_tuner.main(
                [
                    flag,
                    "--model",
                    "Only",
                    "--server",
                    "server",
                    "--models-path",
                    str(tmp_path),
                    "--plain",
                ]
            )
            == 0
        )


def test_resolve_models_paths_prefers_cli_then_saved_then_env(
    monkeypatch, tmp_path
) -> None:
    cli_dir = tmp_path / "cli_models"
    saved_a = tmp_path / "saved_a"
    saved_b = tmp_path / "saved_b"
    disabled_c = tmp_path / "disabled_c"
    env_dir = tmp_path / "env_models"
    for d in (cli_dir, saved_a, saved_b, disabled_c, env_dir):
        d.mkdir()

    monkeypatch.setenv("AUTOTUNER_MODELS", str(env_dir))
    monkeypatch.setattr(
        auto_tuner.app_settings,
        "get_model_paths",
        lambda: [(saved_a, True), (disabled_c, False), (saved_b, True)],
    )
    monkeypatch.setattr(auto_tuner.app_settings, "get_models_path", lambda: saved_a)

    # 1. Explicit CLI --models-path wins over everything.
    paths, source = auto_tuner._resolve_models_paths(str(cli_dir))
    assert paths == [cli_dir]
    assert "CLI" in source

    # 2. Saved enabled model_paths win over stale AUTOTUNER_MODELS env var.
    paths, source = auto_tuner._resolve_models_paths(None)
    assert paths == [saved_a, saved_b]
    assert source == "saved settings"

    # 3. Legacy single get_models_path works when get_model_paths is empty.
    monkeypatch.setattr(auto_tuner.app_settings, "get_model_paths", lambda: [])
    paths, source = auto_tuner._resolve_models_paths(None)
    assert paths == [saved_a]
    assert source == "saved settings"

    # 4. Falls back to AUTOTUNER_MODELS when no saved settings exist.
    monkeypatch.setattr(auto_tuner.app_settings, "get_models_path", lambda: None)
    paths, source = auto_tuner._resolve_models_paths(None)
    assert paths == [env_dir]
    assert "AUTOTUNER_MODELS" in source


def test_scan_model_paths_deduplicates_across_folders(monkeypatch, tmp_path) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    shared = tmp_path / "shared.gguf"
    unique = tmp_path / "unique.gguf"
    shared.write_bytes(b"")
    unique.write_bytes(b"")

    def fake_scan(folder: Path):
        if folder == dir_a:
            return [
                ModelEntry(path=shared, name="Shared", group="G", size_bytes=1),
            ]
        return [
            ModelEntry(path=shared, name="Shared", group="G", size_bytes=1),
            ModelEntry(path=unique, name="Unique", group="G", size_bytes=1),
        ]

    monkeypatch.setattr(auto_tuner, "scan_models", fake_scan)
    found = auto_tuner._scan_model_paths([dir_a, dir_b])
    assert [e.name for e in found] == ["Shared", "Unique"]


def test_saved_llama_build_roots_and_preferred_fork(monkeypatch, tmp_path) -> None:
    build_root = tmp_path / "builds"
    fork_a = build_root / "b13000_vulkan_llama.cpp"
    fork_b = build_root / "b13032_vulkan_llama.cpp"
    for f in (fork_a, fork_b):
        bin_dir = f / "build" / "bin" / "Release"
        bin_dir.mkdir(parents=True)
        exe = bin_dir / ("llama-server.exe" if os.name == "nt" else "llama-server")
        exe.write_bytes(b"binary")
        if os.name != "nt":
            exe.chmod(0o755)

    monkeypatch.delenv("LLAMA_CPP_DIR", raising=False)
    monkeypatch.setattr(
        auto_tuner.app_settings, "get_llama_build_paths", lambda: [(build_root, True)]
    )
    monkeypatch.setattr(
        auto_tuner.app_settings, "get_fork_container_path", lambda: None
    )
    monkeypatch.setattr(auto_tuner.app_settings, "get_fork_path", lambda: fork_a)

    forks = auto_tuner._discover_llama_forks()
    found_paths = {p.resolve() for _n, p in forks}
    assert fork_a.resolve() in found_paths
    assert fork_b.resolve() in found_paths

    picked = auto_tuner._pick_fork(forks, non_interactive=True, preferred=fork_a)
    assert picked is not None and picked.resolve() == fork_a.resolve()


def test_cli_parser_supports_v574_reasoning_and_parallel_flags() -> None:
    args = auto_tuner._parse_args(
        [
            "--reasoning",
            "high",
            "--reasoning-budget",
            "4096",
            "--reasoning-budget-min",
            "256",
            "--reasoning-budget-message",
            "Wrap up now.",
            "--parallel",
            "2",
            "--expert-used-count",
            "12",
            "--indexer-top-k",
            "8192",
            "--yarn-attn-factor",
            "1.15",
        ]
    )
    assert args.reasoning == "high"
    assert args.reasoning_budget == 4096
    assert args.reasoning_budget_min == 256
    assert args.reasoning_budget_message == "Wrap up now."
    assert args.parallel == 2
    assert args.expert_used_count == 12
    assert args.indexer_top_k == 8192
    assert args.yarn_attn_factor == pytest.approx(1.15)


def test_find_compatible_model_server_prefers_active_backend_and_respects_hard_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scanner import ModelEntry
    from settings_loader import ModelProfile

    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    forks: list[tuple[str, Path]] = []
    bins: dict[str, Path] = {}
    for folder in (
        "b13044_vulkan_llama.cpp",
        "b13044_hip_llama.cpp",
        "fpx_b11544_vulkan_llama.cpp",
        "fpx_b12501_vulkan_llama.cpp",
        "fpx_b12501_hip_llama.cpp",
    ):
        root = tmp_path / folder
        sub = root / "build" / "bin" / ("Release" if "vulkan" in folder else "")
        sub.mkdir(parents=True, exist_ok=True)
        exe = sub / exe_name
        exe.write_bytes(b"bin")
        exe.chmod(0o755)
        forks.append((folder, root))
        bins[folder] = exe

    model_path = tmp_path / "Agnes-ROCmFP4.gguf"
    model_path.write_bytes(b"GGUF")
    model = ModelEntry(
        path=model_path,
        name="Agnes-ROCmFP4",
        group="Agnes-AI",
        size_bytes=16 * 1024**3,
        metadata={"general.architecture": "qwen35", "general.file_type": 106},
    )
    profile = ModelProfile(display_name="Agnes", patterns=["agnes"])

    # Only fpx_* binaries accept this model.
    monkeypatch.setattr(
        auto_tuner,
        "check_model_build",
        lambda _m, binary: (
            ("fpx_" in str(binary), "" if "fpx_" in str(binary) else "need rocmfpx", None)
        ),
    )
    monkeypatch.setattr(
        auto_tuner, "check_profile_build", lambda _p, _b: (True, "", None)
    )

    picked_vk = auto_tuner._find_compatible_model_server(
        model, profile, str(bins["b13044_vulkan_llama.cpp"]), discovered_forks=forks
    )
    assert picked_vk is not None and Path(picked_vk) == bins["fpx_b12501_vulkan_llama.cpp"]

    picked_hip = auto_tuner._find_compatible_model_server(
        model, profile, str(bins["b13044_hip_llama.cpp"]), discovered_forks=forks
    )
    assert picked_hip is not None and Path(picked_hip) == bins["fpx_b12501_hip_llama.cpp"]

    # Permanently blocked component profile (e.g. VoxCPM2) returns None immediately.
    blocked_profile = ModelProfile(
        display_name="VoxCPM2",
        patterns=["voxcpm2"],
        runtime_block_reason="not a standalone server model",
    )
    assert (
        auto_tuner._find_compatible_model_server(
            model,
            blocked_profile,
            str(bins["b13044_vulkan_llama.cpp"]),
            discovered_forks=forks,
        )
        is None
    )

    # Already-compatible preferred binary is returned unchanged.
    already = auto_tuner._find_compatible_model_server(
        model, profile, str(bins["fpx_b11544_vulkan_llama.cpp"]), discovered_forks=forks
    )
    assert already == str(bins["fpx_b11544_vulkan_llama.cpp"])


def test_fork_family_normalizes_fpx_sn_and_rn_builds() -> None:
    assert auto_tuner._fork_family("fpx_b12501_hip_llama.cpp") == "fpx_llama"
    assert auto_tuner._fork_backend("fpx_b12501_hip_llama.cpp") == "hip"
    assert auto_tuner._fork_family("sn_b13040_vulkan_llama.cpp") == "sn_llama"
    assert auto_tuner._fork_backend("sn_b13040_vulkan_llama.cpp") == "vulkan"
    assert auto_tuner._fork_family("rn_b13040_hip_llama.cpp") == "rn_llama"
    assert auto_tuner._fork_backend("rn_b13040_hip_llama.cpp") == "hip"


def test_bat_launchers_do_not_hardcode_stale_paths() -> None:
    root = Path(__file__).resolve().parent.parent
    for name in ("AutoTuner_Terminal.bat", "AutoTuner_GUI.bat"):
        lines = (root / name).read_text(encoding="utf-8").splitlines()
        active_sets = [
            line.strip()
            for line in lines
            if line.strip().lower().startswith("set ")
            and ("AUTOTUNER_MODELS=" in line or "LLAMA_CPP_DIR=" in line)
        ]
        assert active_sets == [], f"{name} should not hardcode paths: {active_sets}"
