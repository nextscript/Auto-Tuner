"""Regression tests for llama.cpp b13604 audit, warning elimination, and drafter pairing fixes."""

from __future__ import annotations

import json
from pathlib import Path

import scanner
import tuner
from settings_loader import load_profiles, match_profile
from test_llama_b13435 import _dual_rdna4_system
from test_smoke import _fake_model_md

ROOT = Path(__file__).resolve().parent.parent
SETTINGS_DIR = ROOT / "settings"


def test_b13604_flag_manifest_matches_b13581_and_vulkan_hip_parity() -> None:
    doc_new = json.loads(
        (ROOT / "docs" / "llama-b13604-server-flags.json").read_text(encoding="utf-8")
    )
    doc_old = json.loads(
        (ROOT / "docs" / "llama-b13581-server-flags.json").read_text(encoding="utf-8")
    )

    assert doc_new["tag"] == "b13604"
    assert doc_new["commit"] == "eab7ba7ff"
    assert len(doc_new["flags"]) == 436
    assert set(doc_new["flags"]) == set(doc_old["flags"])
    assert (
        doc_new["binaries"]["vulkan"]["help_sha256"]
        == doc_new["binaries"]["hip"]["help_sha256"]
        == doc_old["binaries"]["vulkan"]["help_sha256"]
    )
    assert "--no-cache-idle-slots" in doc_new["flags"]


def test_b13604_blocker_verified_build_ceilings() -> None:
    assert tuner._QWEN4EXP_MTP_HEAD_VERIFIED_BUILD >= 13604
    assert tuner._QWEN4_HIP_DISABLE_GRAPHS_VERIFIED_BUILD >= 13604
    assert tuner._DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD >= 13604


def test_dflash2_and_minicpm5_2b_26b_drafter_pairing(tmp_path: Path) -> None:
    # dflash2 prefix/infix must be recognized as a draft filename token and
    # stripped when matching against target stems.
    assert scanner._is_draft_filename("dflash2-Qwen4-35B-A3B-Q8_0.gguf", 430_000_000)
    assert scanner._is_draft_filename("Nanbeige4.3-3B-Dflash2-Q8_0.gguf", 900_000_000)
    assert scanner._draft_match_base("dflash2-Qwen4-35B-A3B-Q8_0.gguf") == "qwen4-35b-a3b"
    assert scanner._draft_match_base("Nanbeige4.3-3B-Dflash2-Q8_0.gguf") == "nanbeige4-3-3b"

    q4_target = tmp_path / "Qwen4-35B-A3B-UD-Q6_K_XL.gguf"
    q4_draft = tmp_path / "dflash2-Qwen4-35B-A3B-Q8_0.gguf"
    assert scanner.is_draft_compatible(q4_target, q4_draft) is True

    nb_target = tmp_path / "Nanbeige4.3-3B-BF16.gguf"
    nb_draft = tmp_path / "Nanbeige4.3-3B-Dflash2-Q8_0.gguf"
    assert scanner.is_draft_compatible(nb_target, nb_draft) is True

    # OpenBMB publishes MiniCPM5-2B under "2B" in the target and "2.6B" in
    # its official DSpark head (same 42-layer checkpoint).
    mc_target = tmp_path / "MiniCPM5-2B-F16.gguf"
    mc_draft = tmp_path / "MiniCPM5-2.6B-DSpark.gguf"
    assert scanner._size_labels_conflict(mc_target.name, mc_draft.name) is False
    assert scanner.is_draft_compatible(mc_target, mc_draft) is True

    # Unrelated sizes must still conflict.
    mc15_draft = tmp_path / "MiniCPM5-15B-A2.5B-DSpark.gguf"
    assert scanner._size_labels_conflict(mc_target.name, mc15_draft.name) is True
    assert scanner.is_draft_compatible(mc_target, mc15_draft) is False


def test_cache_ram_zero_emits_no_cache_idle_slots(tmp_path: Path) -> None:
    profiles = load_profiles(SETTINGS_DIR)
    model = _fake_model_md(tmp_path, "TestLlama-8B-Q8_0", 8.0, {"general.architecture": "llama"})
    prof = match_profile(model.name, profiles, arch="llama")
    sys_info = _dual_rdna4_system(backend="Vulkan")

    cfg = tuner.compute_config(model, sys_info, prof, prompt_cache_ram_mib=0)
    cmd = tuner.build_command(model, cfg, prof, enable_prompt_cache=True)
    idx = cmd.index("--cache-ram")
    assert cmd[idx + 1] == "0"
    assert "--no-cache-idle-slots" in cmd
    assert "--cache-reuse" not in cmd

    cfg_on = tuner.compute_config(model, sys_info, prof, prompt_cache_ram_mib=2048)
    cmd_off = tuner.build_command(model, cfg_on, prof, enable_prompt_cache=False)
    assert cmd_off[cmd_off.index("--cache-ram") + 1] == "0"
    assert "--no-cache-idle-slots" in cmd_off

    cmd_on = tuner.build_command(model, cfg_on, prof, enable_prompt_cache=True)
    assert "--no-cache-idle-slots" not in cmd_on
    assert "--cache-reuse" in cmd_on


def test_cache_reuse_skipped_for_mmproj_mrope_iswa_and_nonshiftable(
    tmp_path: Path,
) -> None:
    profiles = load_profiles(SETTINGS_DIR)
    sys_info = _dual_rdna4_system(backend="Vulkan")

    # 1. Multimodal (--mmproj) -> server-context.cpp unconditionally disables cache_reuse
    mm = tmp_path / "mmproj-Test-BF16.gguf"
    mm.write_bytes(b"GGUF")
    vlm = _fake_model_md(tmp_path, "TestVLM-8B-Q8_0", 8.0, {"general.architecture": "llama"})
    vlm.mmproj = mm
    prof_vlm = match_profile(vlm.name, profiles, arch="llama")
    cfg_vlm = tuner.compute_config(vlm, sys_info, prof_vlm, prompt_cache_ram_mib=2048)
    cmd_vlm = tuner.build_command(vlm, cfg_vlm, prof_vlm, enable_prompt_cache=True)
    assert "--cache-reuse" not in cmd_vlm

    # 2. M-RoPE model (rope.dimension_sections) -> get_can_shift() is false
    mrope = _fake_model_md(
        tmp_path,
        "Qwen-AgentWorld-35B-A3B-Q6_K",
        26.0,
        {
            "general.architecture": "qwen35moe",
            "qwen35moe.block_count": 40,
            "qwen35moe.context_length": 262144,
            "qwen35moe.rope.dimension_sections": [11, 11, 10, 0],
        },
    )
    prof_mrope = match_profile(mrope.name, profiles, arch="qwen35moe")
    cfg_mrope = tuner.compute_config(mrope, sys_info, prof_mrope, prompt_cache_ram_mib=2048)
    cmd_mrope = tuner.build_command(mrope, cfg_mrope, prof_mrope, enable_prompt_cache=True)
    assert "--cache-reuse" not in cmd_mrope

    # 3. Partial ISWA (ctx > sliding_window without --swa-full) -> get_can_shift() is false
    iswa = _fake_model_md(
        tmp_path,
        "Bienenelfe-Mini-Q6_K",
        10.0,
        {
            "general.architecture": "bienenelfe1",
            "bienenelfe1.block_count": 50,
            "bienenelfe1.context_length": 262144,
            "bienenelfe1.attention.sliding_window": 513,
        },
    )
    prof_iswa = match_profile(iswa.name, profiles, arch="bienenelfe1")
    cfg_iswa = tuner.compute_config(iswa, sys_info, prof_iswa, prompt_cache_ram_mib=2048)
    cmd_iswa = tuner.build_command(iswa, cfg_iswa, prof_iswa, enable_prompt_cache=True)
    assert "--cache-reuse" not in cmd_iswa

    # With --swa-full explicitly enabled, ISWA cache can shift again.
    cmd_swa_full = tuner.build_command(
        iswa, cfg_iswa, prof_iswa, enable_prompt_cache=True, extra_args=["--swa-full"]
    )
    assert "--cache-reuse" in cmd_swa_full


def test_decision_and_embedding_models_suppress_speculative_and_kev_matches_batch_ubatch(
    tmp_path: Path,
) -> None:
    profiles = load_profiles(SETTINGS_DIR)
    sys_info = _dual_rdna4_system(backend="Vulkan")

    # Kev-4B: causal decision model whose embeddings mode requires n_batch <= n_ubatch.
    kev = _fake_model_md(
        tmp_path,
        "Kev-4B-Q4_K_M",
        2.8,
        {
            "general.architecture": "qwen35",
            "qwen35.block_count": 32,
            "qwen35.context_length": 262144,
            "qwen35.decision.type": "kev",
        },
    )
    prof_kev = match_profile(kev.name, profiles, arch="qwen35")
    cfg_kev = tuner.compute_config(kev, sys_info, prof_kev)
    assert tuner.single_batch_prompt_tokens(kev) == 0
    assert cfg_kev.batch == cfg_kev.ubatch
    assert cfg_kev.prompt_cache_ram_mib == 0
    cmd_kev = tuner.build_command(kev, cfg_kev, prof_kev, enable_ngram=True)
    assert "--spec-type" not in cmd_kev
    assert "--no-cache-idle-slots" in cmd_kev
    assert "--cache-reuse" not in cmd_kev

    # EmbeddingGemma 2: non-causal encoder disables prompt cache & speculative decoding.
    emb = _fake_model_md(
        tmp_path,
        "embeddinggemma-2-Q8_0",
        0.3,
        {
            "general.architecture": "gemma-embedding2",
            "gemma-embedding2.block_count": 24,
            "gemma-embedding2.context_length": 262144,
            "gemma-embedding2.attention.causal": False,
            "gemma-embedding2.pooling_type": 1,
        },
    )
    prof_emb = match_profile(emb.name, profiles, arch="gemma-embedding2")
    cfg_emb = tuner.compute_config(emb, sys_info, prof_emb)
    assert cfg_emb.prompt_cache_ram_mib == 0
    cmd_emb = tuner.build_command(emb, cfg_emb, prof_emb, enable_ngram=True)
    assert "--embeddings" in cmd_emb
    assert "--spec-type" not in cmd_emb
    assert "--no-cache-idle-slots" in cmd_emb
    assert "--cache-reuse" not in cmd_emb
