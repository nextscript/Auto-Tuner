"""Regression & contract tests for AutoTuner v5.7.7 / llama.cpp b13145 + Kolibri-1.1."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any, Dict

import pytest

import autotuner_version
import scanner
import settings_loader
import tuner
from control_api import ApiRuntime, ControlApiServer
from hardware import GPUInfo, SystemInfo
from scanner import ModelEntry

ROOT = Path(__file__).resolve().parent.parent


def _system_dual_rdna4() -> SystemInfo:
    return SystemInfo(
        os_name="Windows",
        cpu_name="Intel Core Ultra 9 285K",
        cpu_cores_physical=24,
        cpu_cores_logical=24,
        total_ram_gb=48.0,
        free_ram_gb=36.0,
        gpus=[
            GPUInfo(
                index=0,
                name="AMD Radeon AI PRO R9700",
                vendor="amd",
                total_vram_mb=32624,
                free_vram_mb=31500,
                hip_index=0,
            ),
            GPUInfo(
                index=1,
                name="AMD Radeon RX 9070 XT",
                vendor="amd",
                total_vram_mb=16304,
                free_vram_mb=15500,
                hip_index=1,
            ),
        ],
    )


def _kolibri_entry(
    name: str,
    *,
    is_v11: bool,
) -> ModelEntry:
    md: Dict[str, Any] = {
        "general.architecture": "kolibri1",
        "general.name": "Kolibri 1.1" if is_v11 else "Kolibri 1",
        "kolibri1.context_length": 262144,
        "kolibri1.block_count": 48,
        "kolibri1.embedding_length": 4096,
        "kolibri1.attention.head_count": 32,
        "kolibri1.attention.head_count_kv": 4,
        "kolibri1.expert_count": 384,
        "kolibri1.expert_used_count": 6,
    }
    if is_v11:
        md["kolibri1.leading_dense_block_count"] = 2
        md["kolibri1.attention.indexer.types"] = [1] * 48
        md["kolibri1.attention.kv_source_map"] = list(range(48))
        md["kolibri1.attention.indexer.top_k"] = 2048
    return ModelEntry(
        name=name,
        path=Path(f"I:/models/Aleph-Alpha/{name}.gguf"),
        group="Aleph-Alpha",
        size_bytes=45_500_000_000,
        metadata=md,
    )


def test_b13145_flags_manifest_and_verified_blocker_stamps() -> None:
    assert autotuner_version.VERSION == "5.7.7"
    assert tuner._QWEN4EXP_MTP_HEAD_VERIFIED_BUILD >= 13145
    assert tuner._DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD >= 13145
    assert tuner._QWEN4_HIP_DISABLE_GRAPHS_VERIFIED_BUILD >= 13145

    b75 = json.loads(
        (ROOT / "docs" / "llama-b13075-server-flags.json").read_text(encoding="utf-8")
    )
    b145 = json.loads(
        (ROOT / "docs" / "llama-b13145-server-flags.json").read_text(encoding="utf-8")
    )
    assert b145["tag"] == "b13145"
    assert b145["flags"] == b75["flags"]
    assert len(b145["flags"]) == 430


def test_kolibri11_detection_runtime_gate_and_single_parallel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bienenelfe_11 = _kolibri_entry("Bienenelfe-1.1-Q4_K_M", is_v11=True)
    kolibri_10 = _kolibri_entry("Kolibri-1-Q4_K_M", is_v11=False)

    assert tuner.is_kolibri11_model(bienenelfe_11) is True
    assert tuner.is_kolibri11_model(kolibri_10) is False

    # Mainline b13122 lacks the PR #32891 kolibri-1.1 marker -> blocked.
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _b: 13122)
    monkeypatch.setattr(
        tuner,
        "_runtime_has_required_markers",
        lambda binary, markers: "k11_" in str(binary) and "kolibri-1.1" in markers,
    )
    ok_mainline, msg_mainline, _ = tuner.check_model_build(
        bienenelfe_11, "b13122_hip_llama.cpp/llama-server.exe"
    )
    assert ok_mainline is False
    assert "PR #32891" in msg_mainline

    ok_k11, msg_k11, _ = tuner.check_model_build(
        bienenelfe_11, "k11_b12933_hip_llama.cpp/llama-server.exe"
    )
    assert ok_k11 is True
    assert msg_k11 == ""

    # Kolibri 1.0 stays runnable on mainline b13122.
    ok_k10, _, _ = tuner.check_model_build(
        kolibri_10, "b13122_hip_llama.cpp/llama-server.exe"
    )
    assert ok_k10 is True

    # Kolibri-1.1 must clamp n_parallel to 1 (PR #32891 GGML_ASSERT(k->ne[3] == 1)).
    profiles = settings_loader.load_profiles(ROOT / "settings")
    profile = settings_loader.match_profile(
        bienenelfe_11.name, profiles, bienenelfe_11.architecture
    )
    cfg = tuner.compute_config(
        bienenelfe_11,
        _system_dual_rdna4(),
        profile=profile,
        mode="coding",
    )
    assert cfg.n_parallel == 1


def test_mmproj_whitespace_after_prefix_pairs_llama4_scout(tmp_path: Path) -> None:
    assert (
        scanner._normalize_mmproj("mmproj- Llama-4-Scout-17B-16E-Instruct-BF16.gguf")
        == "llama-4-scout-17b-16e-instruct"
    )
    assert (
        scanner._normalize_mmproj("mmproj-Llama-4-Scout-17B-16E-Instruct-BF16.gguf")
        == "llama-4-scout-17b-16e-instruct"
    )


def test_minicpm5_moe_profile_context_and_dspark_defaults() -> None:
    profiles = settings_loader.load_profiles(ROOT / "settings")
    profile = settings_loader.match_profile(
        "MiniCPM5-15B-A2.5B-Q8_0", profiles, "minicpm5_moe"
    )
    assert profile.source_file == "minicpm5-moe.yaml"
    assert profile.max_context == 524288
    assert profile.draft_max == 7
    assert profile.draft_p_min == 0.0


def test_nanbeige43_looped_kv_layers_and_profile() -> None:
    profiles = settings_loader.load_profiles(ROOT / "settings")
    p43 = settings_loader.match_profile("Nanbeige4.3-3B-BF16", profiles, "nanbeige")
    p42 = settings_loader.match_profile("Nanbeige4.2-3B-Q8_0", profiles, "nanbeige")
    assert p43.source_file == "nanbeige-4_3.yaml"
    assert p43.max_context == 524288
    assert p42.source_file == "nanbeige-4_2.yaml"
    assert p42.max_context == 262144

    md = {
        "general.architecture": "nanbeige",
        "nanbeige.block_count": 22,
        "nanbeige.num_loops": 2,
        "nanbeige.context_length": 524288,
        "nanbeige.embedding_length": 3072,
        "nanbeige.attention.head_count": 48,
        "nanbeige.attention.head_count_kv": 8,
        "nanbeige.attention.key_length": 128,
        "nanbeige.attention.value_length": 128,
        "nanbeige.skip_loop_final_norm": False,
    }
    assert scanner.metadata_loop_params(md) == (22, 0, 22, 2)
    assert scanner.metadata_effective_layer_count(md) == 44
    assert scanner.metadata_attention_layer_count(md) == 44
    entry = ModelEntry(
        name="Nanbeige4.3-3B-BF16",
        path=Path("I:/models/Nanbeige/Nanbeige4.3-3B-BF16.gguf"),
        group="Nanbeige",
        size_bytes=8_344_000_000,
        metadata=md,
    )
    cfg = tuner.compute_config(entry, _system_dual_rdna4(), profile=p43)
    # 44 looped KV layers at 524k q4_0 need ~28.16 GB KV + 7.77 GB weights ->
    # must exceed single-32 GB card budget and span both GPUs rather than OOMing.
    assert cfg.estimated_kv_gb > 25.0
    assert cfg.env_overrides.get("HIP_VISIBLE_DEVICES") == "0,1"


def test_control_api_runtimes_probe_executes_in_parallel_preserving_order() -> None:
    active = 0
    max_active = 0
    lock = threading.Lock()

    def slow_probe(runtime: ApiRuntime) -> ApiRuntime:
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.08)
        with lock:
            active -= 1
        return runtime

    api = ControlApiServer(
        port=0,
        token="test-token-with-at-least-sixteen-characters",
        switch_callback=lambda _m, _t, _o: {},
        runtime_probe=slow_probe,
    )
    items = [
        ApiRuntime(
            id=f"rt-{i}",
            label=f"rt-{i}",
            server_binary=f"C:/builds/rt-{i}/llama-server.exe",
            backend="vulkan",
            is_default=(i == 0),
        )
        for i in range(6)
    ]
    api.update_runtimes(items, "rt-0")
    t0 = time.monotonic()
    result = api.runtimes(probe=True)
    elapsed = time.monotonic() - t0

    assert [r.id for r in result] == [f"rt-{i}" for i in range(6)]
    assert max_active >= 2
    assert elapsed < 0.40


def test_scan_lazarus_default_markdown_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if "numpy" not in sys.modules:
        fake_np = types.ModuleType("numpy")
        fake_np.ndarray = object  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "numpy", fake_np)
    if "gguf" not in sys.modules:
        fake_gguf = types.ModuleType("gguf")
        fake_gguf.GGUFReader = object  # type: ignore[attr-defined]
        fake_gguf.GGUFValueType = object  # type: ignore[attr-defined]
        fake_gguf.quants = object  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "gguf", fake_gguf)
    script = ROOT / "scan models" / "scan_lazarus.py"
    spec = importlib.util.spec_from_file_location("scan_lazarus_mod", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sample_results = [
        {
            "id": "ModelA-Q4_K_M.gguf",
            "status": "OK",
            "arch": "llama",
            "last_blk": 31,
            "components": {},
            "alerts": [],
            "template_hits": "",
            "dt": 1.25,
        },
        {
            "id": "ModelB-Q8_0.gguf",
            "status": "OK",
            "arch": "llama4",
            "last_blk": 47,
            "components": {},
            "alerts": [],
            "template_hits": "Chat template: contains http(s):// URL",
            "dt": 0.9,
        },
    ]
    md_path = tmp_path / "lazarus_report.md"
    mod.write_markdown_report(
        sample_results,
        [("mmproj-ModelA.gguf", "mmproj")],
        str(md_path),
        target_label=str(tmp_path),
        elapsed_s=2.15,
    )
    text = md_path.read_text(encoding="utf-8")
    assert "# Lazarus" in text
    assert "ModelA-Q4_K_M.gguf" in text
    assert "ModelB-Q8_0.gguf" in text
    assert "mmproj-ModelA.gguf" in text
    assert "WARNUNG" in text
