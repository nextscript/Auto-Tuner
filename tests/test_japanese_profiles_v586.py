"""Regression tests for v5.8.6 Japanese LLM profiles (Edama Petit 0.1 & LLM-jp-4.1)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import hardware
import scanner
import tuner
from settings_loader import load_profiles, match_profile

ROOT = Path(__file__).resolve().parent.parent
SETTINGS_DIR = ROOT / "settings"
LANG_DIR = ROOT / "assets" / "languages"


def _edama_petit_metadata() -> dict:
    """Exact 52-layer hybrid metadata from edama-petit-0.1-31b-a3b-Q8_0.gguf."""
    ffn = [
        0, 1856, 0, 1856, 0, 0, 1856, 0, 1856, 0, 1856, 0, 0, 1856,
        0, 1856, 0, 1856, 0, 0, 1856, 0, 1856, 0, 1856, 0, 0, 1856,
        0, 1856, 0, 1856, 0, 0, 1856, 0, 1856, 0, 1856, 0, 1856, 0,
        0, 1856, 0, 1856, 0, 1856, 0, 1856, 0, 1856,
    ]
    kv_heads = [0] * 52
    for idx in (5, 12, 19, 26, 33, 42):
        kv_heads[idx] = 2
    return {
        "general.architecture": "nemotron_h_moe",
        "general.name": "Edama Petit 0.1 31b A3B",
        "general.organization": "Third Intelligence",
        "nemotron_h_moe.block_count": 52,
        "nemotron_h_moe.context_length": 262144,
        "nemotron_h_moe.embedding_length": 2688,
        "nemotron_h_moe.feed_forward_length": ffn,
        "nemotron_h_moe.attention.head_count": 32,
        "nemotron_h_moe.attention.head_count_kv": kv_heads,
        "nemotron_h_moe.attention.key_length": 128,
        "nemotron_h_moe.attention.value_length": 128,
        "nemotron_h_moe.rope.dimension_count": 84,
        "nemotron_h_moe.expert_count": 128,
        "nemotron_h_moe.expert_used_count": 6,
        "nemotron_h_moe.expert_shared_count": 1,
        "nemotron_h_moe.expert_feed_forward_length": 1856,
        "nemotron_h_moe.expert_shared_feed_forward_length": 3712,
        "nemotron_h_moe.ssm.conv_kernel": 4,
        "nemotron_h_moe.ssm.state_size": 128,
        "nemotron_h_moe.ssm.group_count": 8,
        "nemotron_h_moe.ssm.inner_size": 4096,
        "nemotron_h_moe.ssm.time_step_rank": 64,
        "nemotron_h_moe.vocab_size": 65280,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "starcoder",
        "tokenizer.ggml.normalizer.nfc": True,
        "tokenizer.ggml.clean_spaces": False,
    }


def _fake_model(tmp_path: Path, name: str, size_gb: float, md: dict) -> scanner.ModelEntry:
    path = tmp_path / f"{name}.gguf"
    path.write_bytes(b"GGUF")
    return scanner.ModelEntry(
        path=path,
        name=name,
        group=".",
        size_bytes=int(size_gb * (1024**3)),
        metadata=md,
    )


@pytest.mark.parametrize(
    "name",
    [
        "edama-petit-0.1-31b-a3b-Q8_0",
        "edama_petit_0.1_31b_a3b_NVFP4",
        "edamapetit-0.1-Q4_K_M",
    ],
)
def test_edama_petit_profile_matching_and_contract(name: str) -> None:
    profiles = load_profiles(SETTINGS_DIR)
    prof = match_profile(name, profiles, arch="nemotron_h_moe")
    assert prof.source_file == "edama-petit.yaml"
    assert prof.min_llama_build == 11814
    assert prof.max_context == 65536
    assert prof.recommended_kv_quant == "q8_0"
    assert prof.performance_target == "throughput"
    expected_sampling = {
        "temperature": 1.0,
        "top_k": 20,
        "top_p": 0.95,
        "min_p": 0.0,
        "repeat_penalty": 1.0,
        "presence_penalty": 0.0,
    }
    assert prof.sampling["chat"] == expected_sampling
    assert prof.sampling["coding"] == expected_sampling
    assert prof.extra_args == ["--jinja"]


@pytest.mark.parametrize(
    "name,expected",
    [
        ("Nemotron-3-Super-120B-A12B-Q4_K_M", "nemotron-3-super.yaml"),
        ("Nemotron-3.5-Lightning-30B-A3B-Q8_0", "nemotron-3_5.yaml"),
        ("community-nemotron-merge-Q4_K_M", "_default.yaml"),
    ],
)
def test_edama_petit_does_not_claim_shared_nemotron_arch(
    name: str, expected: str
) -> None:
    profiles = load_profiles(SETTINGS_DIR)
    prof = match_profile(name, profiles, arch="nemotron_h_moe")
    assert prof.source_file == expected
    assert prof.source_file != "edama-petit.yaml"


def test_edama_petit_build_gate_hybrid_memory_and_reasoning_budget_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profiles = load_profiles(SETTINGS_DIR)
    md = _edama_petit_metadata()
    model = _fake_model(tmp_path, "edama-petit-0.1-31b-a3b-Q8_0", 30.92, md)
    prof = match_profile(model.name, profiles, arch="nemotron_h_moe")

    # Hybrid accounting: 6 GQA attention layers + 23 Mamba-2 SSM layers.
    assert scanner.metadata_is_hybrid_architecture(md) is True
    assert scanner.metadata_attention_layer_count(md) == 6
    # 6 attn layers * 2 kv_heads * (128 + 128) * 2 B = 6,144 B/tok F16 KV.
    assert tuner.kv_per_token_mb_from_metadata(md) == pytest.approx(
        6144.0 / (1024.0 * 1024.0), rel=1e-6
    )
    # 23 Mamba-2 layers recurrent state (~95.23 MiB per slot).
    rec_mib = tuner.recurrent_state_gb_from_metadata(md, n_parallel=1) * 1024.0
    assert rec_mib == pytest.approx(95.234375, rel=1e-5)

    # Build gate enforces b11814+ (PR #30940 clean_spaces).
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _b: 11813)
    ok_old, msg_old, _ = tuner.check_profile_build(prof, "old-llama-server")
    assert not ok_old and "11814" in msg_old

    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _b: 11814)
    ok_new, _, _ = tuner.check_profile_build(prof, "new-llama-server")
    assert ok_new

    # User --reasoning-budget override must pass through untouched (not shadowed by profile.extra_args).
    sys_info = hardware.SystemInfo(
        os_name="Windows 11",
        cpu_name="Test CPU",
        cpu_cores_physical=16,
        cpu_cores_logical=16,
        total_ram_gb=64.0,
        free_ram_gb=48.0,
        gpus=[
            hardware.GPUInfo(
                index=0,
                name="Test GPU 48GB",
                vendor="amd",
                total_vram_mb=49152,
                free_vram_mb=48000,
                runtime_backend="Vulkan",
                runtime_device="Vulkan0",
            )
        ],
    )
    cfg = tuner.compute_config(model, sys_info, prof)
    cmd = tuner.build_command(
        model,
        cfg,
        prof,
        server_binary="llama-server",
        extra_args=["--reasoning-budget", "32768"],
    )
    assert "--jinja" in cmd
    assert "--reasoning-preserve" not in cmd
    assert cmd.count("--reasoning-budget") == 1
    assert cmd[cmd.index("--reasoning-budget") + 1] == "32768"


@pytest.mark.parametrize(
    "name,expected",
    [
        ("llm-jp-4.1-33b-thinking-Q4_K_M", "llm-jp-4_1.yaml"),
        ("llm_jp_4.1_33b_thinking_Q4_K_M", "llm-jp-4_1.yaml"),
        ("llm_jp_4_1_33b_thinking_Q4_K_M", "llm-jp-4_1.yaml"),
        ("llmjp-4.1-8b-thinking-Q4_K_M", "llm-jp-4_1.yaml"),
        ("llmjp4.1-32b-a3b-thinking-Q4_K_M", "llm-jp-4_1.yaml"),
        ("llm-jp-4-8b-thinking-Q4_K_M", "_default.yaml"),
        ("llm-jp-4-33b-thinking-Q4_K_M", "_default.yaml"),
    ],
)
def test_llm_jp_4_1_hardened_patterns_preserve_4_0_exclusion(
    name: str, expected: str
) -> None:
    profiles = load_profiles(SETTINGS_DIR)
    prof = match_profile(name, profiles, arch="llama")
    assert prof.source_file == expected
    if expected != "llm-jp-4_1.yaml":
        assert prof.source_file != "llm-jp-4_1.yaml"


def test_profile_count_and_localized_edama_notes() -> None:
    profiles = load_profiles(SETTINGS_DIR)
    assert len(profiles) >= 172
    edama = next(p for p in profiles if p.source_file == "edama-petit.yaml")
    en_canonical = " ".join(edama.notes.split())

    packs = sorted(LANG_DIR.glob("*.json"))
    assert len(packs) == 9
    for pack_path in packs:
        data = json.loads(pack_path.read_text(encoding="utf-8"))
        notes = data["profile_notes"]
        assert "edama-petit.yaml" in notes, pack_path.name
        assert notes["edama-petit.yaml"].strip(), pack_path.name
        if pack_path.name == "01-en-GB.json":
            assert notes["edama-petit.yaml"] == en_canonical
