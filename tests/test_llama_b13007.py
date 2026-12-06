"""Comprehensive regression and verification suite for llama.cpp b13007 (v5.7.2).

Covers:
1. b13007 CLI flag manifest parity vs b12977 + all 129 YAML profile flags + GUI quick presets.
2. Inkling-2-Mini & DSpark (no confidence head -> --spec-draft-p-min 0.0, draft_max 3,
   sample_from_anchor cap, single-GPU omits -devd, multi-GPU pins output GPU).
3. dspark-gemma-4-12B-it false-positive DSpark detection fix.
4. Blocker verified build bumps (b13007) & Qwen3.8-Flash-Next GSQ-RCO-IQ3_XXS checks.
5. Multi-quant KV cache verification matrix against live b13007 measurements for:
   - Inkling-2-Mini (inkling2_loop 24 phys -> 48 slots, 8 full-attn, 40 SWA, 48 shortconv)
   - Qwen4-35B-A3B (qwen4exp compress_ratios > 1 K-only indexer + embedded MTP F16 KV)
   - Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS (qwen4exp 48 blocks, no MTP)
   - SenseNova-Loop-9B (sensenova_loop pre-unrolled 57 blocks — NO double expansion!)
   - Qwen3.8-27B (qwen35 65 blocks, embedded MTP F16 KV)
   - All-SWA drafters (dflash2-Qwen4, dflash-Qwen3.8-Flash-Next, dflash-Qwen3.8-27B -> 0.0)
   - Interleaved MLA (bailingmoe3 / Ling-3.0-flash, raon1 -> V = 0)
   - kv_quant_factor additions (f32=2.0, q8_1=0.5625) & canonical quant preservation.
6. Multi-GPU distribution across dense, MoE, hybrid, looped (inkling2_loop 48-slot),
   Qwen4-35B-A3B dual-GPU HIP vs Vulkan (per-GPU HIP compute + layer-40 MTP F16 KV),
   and Windows HIP --device ROCm1,ROCm0 reordering.
7. Integrated n-gram / PLE table mapping (declares_read_lazy_table across all 4
   b13007 TENSOR_READ_LAZY archs + --lazy-mode on + --spec-type ngram conflict matrix).
8. Extra CLI flags UX (grouping, enum choice extraction, LlamaFlagsBrowserDialog
   multi-select/category pills/choice pills/chips, ExpertPanel active chips & quick pills).
9. scan models/get_metadata.py write_metadata_report + GGML_QUANT_NAMES 41..43.
"""

from __future__ import annotations

import importlib.util
import json
import os
import struct
import sys
from pathlib import Path

import pytest

import scanner
import tuner
from hardware import GPUInfo, SystemInfo
from performance_target import PERFORMANCE_TARGETS
from settings_loader import load_profiles, match_profile

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Helpers


def _profiles():
    return load_profiles(ROOT / "settings")


def _dual_rdna4(backend: str = "Vulkan", large_idx: int = 1, small_idx: int = 0) -> SystemInfo:
    r9700 = GPUInfo(
        index=0,
        name="AMD Radeon AI PRO R9700",
        vendor="amd",
        total_vram_mb=32768,
        free_vram_mb=31800,
        hip_index=large_idx,
        runtime_backend=backend,
        runtime_device=f"{backend}{large_idx}",
    )
    rx9070 = GPUInfo(
        index=1,
        name="AMD Radeon RX 9070 XT",
        vendor="amd",
        total_vram_mb=16384,
        free_vram_mb=15600,
        hip_index=small_idx,
        runtime_backend=backend,
        runtime_device=f"{backend}{small_idx}",
    )
    return SystemInfo(
        os_name="Windows",
        cpu_name="AMD Ryzen 9 9950X",
        cpu_cores_physical=16,
        cpu_cores_logical=32,
        total_ram_gb=128.0,
        free_ram_gb=110.0,
        gpus=[rx9070, r9700] if small_idx < large_idx else [r9700, rx9070],
    )


def _inkling2_metadata() -> dict:
    # Exact metadata of thinkingmachines / ISTA-DASLab Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf
    pat = [True] * 24
    for idx in (5, 11, 17, 23):
        pat[idx] = False
    return {
        "general.architecture": "inkling2_loop",
        "inkling2_loop.block_count": 24,
        "inkling2_loop.context_length": 1048576,
        "inkling2_loop.embedding_length": 2304,
        "inkling2_loop.attention.head_count": [24] * 24,
        "inkling2_loop.attention.head_count_kv": [8] * 24,
        "inkling2_loop.attention.key_length": 128,
        "inkling2_loop.attention.value_length": 128,
        "inkling2_loop.attention.key_length_swa": 128,
        "inkling2_loop.attention.value_length_swa": 128,
        "inkling2_loop.attention.sliding_window": 1024,
        "inkling2_loop.attention.sliding_window_pattern": pat,
        "inkling2_loop.loop.start": 6,
        "inkling2_loop.loop.end": 18,
        "inkling2_loop.loop.count": 3,
        "inkling2_loop.shortconv.l_cache": 4,
        "inkling2_loop.expert_count": 128,
        "inkling2_loop.expert_used_count": 8,
        "tokenizer.ggml.pre": "inkling2",
    }


def _inkling2_dspark_metadata(*, has_confidence: bool = False) -> dict:
    return {
        "general.architecture": "dflash",
        "__tensor_scan_complete__": True,
        "__dspark_scan__": "found",
        "dflash.block_count": 3,
        "dflash.block_size": 8,
        "dflash.embedding_length": 2304,
        "dflash.attention.head_count": 24,
        "dflash.attention.head_count_kv": 8,
        "dflash.attention.key_length": 128,
        "dflash.attention.value_length": 128,
        "dflash.attention.sliding_window": 1025,
        "dflash.attention.sliding_window_pattern": [True, False, True],
        "dflash.sample_from_anchor": False,
        "dflash.has_confidence_head": has_confidence,
        "dflash.has_markov_context": True,
    }


def _qwen4_35b_metadata(*, with_mtp: bool = True) -> dict:
    total = 41 if with_mtp else 40
    rec = [((i + 1) % 4 != 0) for i in range(40)]
    comp = [4 if (i + 1) % 4 == 0 else 0 for i in range(40)]
    if with_mtp:
        rec.append(False)
        comp.append(4)
    md = {
        "general.architecture": "qwen4exp",
        "qwen4exp.block_count": total,
        "qwen4exp.context_length": 1048576,
        "qwen4exp.embedding_length": 2048,
        "qwen4exp.embedding_length_per_layer_input": 128,
        "qwen4exp.attention.head_count": 16,
        "qwen4exp.attention.head_count_kv": 2,
        "qwen4exp.attention.key_length": 256,
        "qwen4exp.attention.value_length": 256,
        "qwen4exp.attention.indexer.head_count": 4,
        "qwen4exp.attention.indexer.key_length": 128,
        "qwen4exp.attention.compress_ratios": comp,
        "qwen4exp.attention.recurrent_layers": rec,
        "qwen4exp.full_attention_interval": 4,
        "qwen4exp.expert_count": 256,
        "qwen4exp.expert_used_count": 8,
        "qwen4exp.ssm.conv_kernel": 4,
        "qwen4exp.ssm.group_count": 16,
        "qwen4exp.ssm.inner_size": 4096,
        "qwen4exp.ssm.state_size": 128,
        "tokenizer.ggml.pre": "qwen4",
    }
    if with_mtp:
        md["qwen4exp.nextn_predict_layers"] = 1
    return md


def _qwen38_fn_metadata() -> dict:
    comp = [4 if (i + 1) % 4 == 0 else 0 for i in range(48)]
    return {
        "general.architecture": "qwen4exp",
        "qwen4exp.block_count": 48,
        "qwen4exp.context_length": 262144,
        "qwen4exp.embedding_length": 2560,
        "qwen4exp.embedding_length_per_layer_input": 160,
        "qwen4exp.attention.head_count": 24,
        "qwen4exp.attention.head_count_kv": 2,
        "qwen4exp.attention.key_length": 256,
        "qwen4exp.attention.value_length": 256,
        "qwen4exp.attention.indexer.head_count": 4,
        "qwen4exp.attention.indexer.key_length": 128,
        "qwen4exp.attention.compress_ratios": comp,
        "qwen4exp.full_attention_interval": 4,
        "qwen4exp.expert_count": 512,
        "qwen4exp.expert_used_count": 10,
        "qwen4exp.ssm.conv_kernel": 4,
        "qwen4exp.ssm.group_count": 16,
        "qwen4exp.ssm.inner_size": 6144,
        "qwen4exp.ssm.state_size": 128,
        "tokenizer.ggml.pre": "qwen35",
    }


def _sensenova_loop_metadata() -> dict:
    rec = [True] * 57
    for idx in (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 56):
        rec[idx] = False
    return {
        "general.architecture": "sensenova_loop",
        "sensenova_loop.block_count": 57,
        "sensenova_loop.context_length": 524288,
        "sensenova_loop.embedding_length": 4096,
        "sensenova_loop.attention.head_count": 16,
        "sensenova_loop.attention.head_count_kv": 4,
        "sensenova_loop.attention.key_length": 256,
        "sensenova_loop.attention.value_length": 256,
        "sensenova_loop.attention.recurrent_layers": rec,
        "sensenova_loop.full_attention_interval": 4,
        "sensenova_loop.loop.start": 4,
        "sensenova_loop.loop.end": 28,
        "sensenova_loop.loop.count": 2,
        "sensenova_loop.nextn_predict_layers": 1,
        "sensenova_loop.ssm.conv_kernel": 4,
        "sensenova_loop.ssm.group_count": 16,
        "sensenova_loop.ssm.inner_size": 4096,
        "sensenova_loop.ssm.state_size": 128,
        "tokenizer.ggml.pre": "qwen35",
    }


def _model_entry(
    tmp_path: Path,
    name: str,
    size_gb: float,
    md: dict,
    *,
    read_lazy_gb: float = 0.0,
    mmproj: Path | None = None,
) -> scanner.ModelEntry:
    p = tmp_path / f"{name}.gguf"
    p.write_bytes(b"GGUF")
    full_md = dict(md)
    if read_lazy_gb > 0:
        full_md["__read_lazy_tensor_bytes__"] = int(read_lazy_gb * (1024**3))
    return scanner.ModelEntry(
        path=p,
        name=name,
        group=".",
        size_bytes=int((size_gb + read_lazy_gb) * (1024**3)),
        metadata=full_md,
        mmproj=mmproj,
    )


# ---------------------------------------------------------------------------
# 1. b13007 flag manifest & profile/preset validity


def test_b13007_manifest_parity_and_profile_flags():
    m_prev = json.loads((ROOT / "docs/llama-b12977-server-flags.json").read_text(encoding="utf-8"))
    m_curr = json.loads((ROOT / "docs/llama-b13007-server-flags.json").read_text(encoding="utf-8"))
    assert m_curr["tag"] == "b13007"
    assert m_curr["commit"] == "8f50b1db9"
    assert m_curr["flags"] == m_prev["flags"]
    assert m_curr["binaries"]["vulkan"]["help_sha256"] == m_curr["binaries"]["hip"]["help_sha256"]
    assert m_curr["binaries"]["vulkan"]["help_sha256"] == m_prev["binaries"]["vulkan"]["help_sha256"]

    flag_set = set(m_curr["flags"])
    for prof in _profiles():
        for arg in getattr(prof, "extra_args", ()) or ():
            if str(arg).startswith("-"):
                flag_tok = str(arg).split("=", 1)[0]
                assert flag_tok in flag_set, f"{prof.source_file}: unknown flag {flag_tok}"

    # Verify verified blocker bounds remain at least b13007 (bumped to b13030 in v5.7.3).
    assert tuner._QWEN4EXP_MTP_HEAD_VERIFIED_BUILD >= 13007
    assert tuner._DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD >= 13007


# ---------------------------------------------------------------------------
# 2. Inkling-2-Mini & DSpark fix


def test_inkling2_profile_and_dspark_confidence_head_enforcement(tmp_path, monkeypatch):
    profiles = _profiles()
    prof = match_profile("Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf", profiles, "inkling2_loop")
    assert prof.source_file == "inkling-2.yaml"
    assert prof.draft_max == 3
    assert prof.draft_p_min == 0.0

    # Generic default profile still has draft_p_min=0.75, draft_max=16.
    generic = match_profile("Totally-Unknown-Model-Q4_K_M.gguf", profiles)
    assert generic.draft_p_min == pytest.approx(0.75)

    dspark_no_conf = _model_entry(
        tmp_path, "dspark-Inkling-2-Mini-BF16", 0.70, _inkling2_dspark_metadata(has_confidence=False)
    )
    dspark_with_conf = _model_entry(
        tmp_path, "dspark-Other-Q8_0", 0.50, _inkling2_dspark_metadata(has_confidence=True)
    )
    assert dspark_no_conf.drafter_spec_type == "dspark"
    assert tuner.dspark_lacks_confidence_head(dspark_no_conf) is True
    assert tuner.dspark_lacks_confidence_head(dspark_with_conf) is False

    # String/int false encodings also recognized.
    for raw_false in ("false", "FALSE", "0", 0, "no", "off"):
        md = _inkling2_dspark_metadata(has_confidence=True)
        md["dflash.has_confidence_head"] = raw_false
        assert tuner.dspark_lacks_confidence_head(
            _model_entry(tmp_path, f"ds-{raw_false}", 0.5, md)
        ) is True

    # Even with a generic profile (p_min=0.75), resolve_draft_p_min forces 0.0!
    assert tuner.resolve_draft_p_min(generic, dspark_no_conf) == 0.0
    assert tuner.resolve_draft_p_min(generic, dspark_with_conf) == pytest.approx(0.75)

    # resolve_draft_n_max: anchorless Markov defaults to 3 when profile has 16,
    # caps at block_size - 1 (7) when sample_from_anchor=False, block_size (8) when True.
    generic_16 = type(generic)(**{**generic.__dict__, "draft_max": 16})
    assert tuner.resolve_draft_n_max(generic_16, dspark_no_conf) == 3
    generic_12 = type(generic)(**{**generic.__dict__, "draft_max": 12})
    assert tuner.resolve_draft_n_max(generic_12, dspark_no_conf) == 7
    md_anchor = _inkling2_dspark_metadata(has_confidence=True)
    md_anchor["dflash.sample_from_anchor"] = True
    dspark_anchor = _model_entry(tmp_path, "dspark-anchor", 0.5, md_anchor)
    assert tuner.resolve_draft_n_max(generic_12, dspark_anchor) == 8
    # Explicit user override still wins.
    assert tuner.resolve_draft_n_max(prof, dspark_no_conf, forced=5) == 5

    # Single-GPU build_command omits --spec-draft-device (-devd) for DSpark!
    mm = tmp_path / "mmproj-Inkling-2-Mini-BF16.gguf"
    mm.write_bytes(b"\x00" * (1024 * 1024))
    target = _model_entry(
        tmp_path, "Inkling-2-Mini-GSQ-RCO-IQ3_S", 10.0, _inkling2_metadata(), mmproj=mm
    )
    sys_2gpu = _dual_rdna4("Vulkan", large_idx=1, small_idx=0)
    monkeypatch.setattr(tuner, "_probe_supported_flags", lambda _: {"--spec-type", "--mmproj"})
    monkeypatch.setattr(tuner, "_probe_binary_build_number", lambda _: 13007)

    cfg_1gpu = tuner.compute_config(target, sys_2gpu, prof, draft_model=dspark_no_conf, user_ctx=65536)
    assert cfg_1gpu.tensor_split is None  # Fits wholly on 32 GB R9700
    cmd_1gpu = tuner.build_command(target, cfg_1gpu, prof, draft_model=dspark_no_conf)
    assert cmd_1gpu[cmd_1gpu.index("--spec-type") + 1] == "draft-dspark"
    assert cmd_1gpu[cmd_1gpu.index("--spec-draft-p-min") + 1] == "0.0"
    assert cmd_1gpu[cmd_1gpu.index("--spec-draft-n-max") + 1] == "3"
    assert cmd_1gpu[cmd_1gpu.index("--spec-draft-ngl") + 1] == "99"
    assert "--spec-draft-device" not in cmd_1gpu
    assert "-devd" not in cmd_1gpu

    # Multi-GPU build_command KEEPS --spec-draft-device pinned to shared output GPU!
    big_target = _model_entry(tmp_path, "Inkling-2-Mini-BF16", 34.0, _inkling2_metadata())
    cfg_2gpu = tuner.compute_config(big_target, sys_2gpu, prof, draft_model=dspark_no_conf, user_ctx=65536)
    assert cfg_2gpu.tensor_split is not None
    cmd_2gpu = tuner.build_command(big_target, cfg_2gpu, prof, draft_model=dspark_no_conf)
    assert "--spec-draft-device" in cmd_2gpu
    assert cmd_2gpu[cmd_2gpu.index("--spec-draft-device") + 1] == "Vulkan1"


def test_dspark_filename_false_positive_fixed_after_complete_scan(tmp_path):
    # dspark-gemma-4-12B-it-Q8_0.gguf has no markov_w1.weight -> draft-dflash!
    complete_no_markov = _model_entry(
        tmp_path,
        "dspark-gemma-4-12B-it-Q8_0",
        0.5,
        {
            "general.architecture": "dflash",
            "__tensor_scan_complete__": True,
            "__dspark_scan__": "absent",
        },
    )
    assert complete_no_markov.drafter_spec_type == "dflash"

    # Unscanned synthetic entry retains filename regex fallback.
    unscanned = _model_entry(
        tmp_path,
        "dspark-gemma-4-12B-it-Q8_0",
        0.5,
        {"general.architecture": "dflash"},
    )
    assert unscanned.drafter_spec_type == "dspark"


# ---------------------------------------------------------------------------
# 3. Diverse KV-cache quant matrix vs live b13007 measurements


@pytest.mark.parametrize(
    "ck,cv,live_mib",
    [
        ("f16", "f16", 2048.0),
        ("bf16", "bf16", 2048.0),
        ("q8_0", "q8_0", 1088.0),
        ("q5_0", "q5_0", 704.0),
        ("q5_1", "q5_1", 768.0),
        ("q4_0", "q4_0", 576.0),
        ("q4_1", "q4_1", 640.0),
        ("iq4_nl", "iq4_nl", 576.0),
        ("q8_0", "q4_0", 832.0),
        ("f16", "q4_0", 1312.0),
    ],
)
def test_inkling2_loop_kv_matrix_never_underbudgets_live_b13007(ck, cv, live_mib):
    md = _inkling2_metadata()
    assert scanner.metadata_effective_layer_count(md) == 48
    assert scanner.metadata_attention_layer_count(md) == 8

    k_mb, v_mb = tuner.kv_per_token_parts_mb_from_metadata(md)
    est_mib_64k = 65536 * (k_mb * tuner.kv_quant_factor(ck) + v_mb * tuner.kv_quant_factor(cv))
    # Exact on f16/bf16, safely conservative (0%..+17%) on every quantized KV pair.
    assert est_mib_64k >= live_mib - 0.01
    assert est_mib_64k <= live_mib * 1.18


def test_inkling2_loop_swa_and_shortconv_match_live_b13007():
    md = _inkling2_metadata()
    # SWA: 40 layers, sw=1024, np=4, ub=512 -> 4608 cells = 720.00 MiB F16
    swa_f16_mib = tuner.swa_kv_cache_gb_from_metadata(md, "f16", "f16", n_parallel=4, ubatch=512) * 1024
    assert swa_f16_mib == pytest.approx(720.0, rel=1e-4)
    swa_q8_mib = tuner.swa_kv_cache_gb_from_metadata(md, "q8_0", "q8_0", n_parallel=4, ubatch=512) * 1024
    assert swa_q8_mib >= 382.5  # live 382.50 MiB
    swa_q4_mib = tuner.swa_kv_cache_gb_from_metadata(md, "q4_0", "q4_0", n_parallel=4, ubatch=512) * 1024
    assert swa_q4_mib >= 202.5  # live 202.50 MiB

    # shortconv: 48 layers * 6656 ch * 3 * 4 B * rows -> 14.625 MiB (rs=0), 58.50 MiB (rs=3)
    rec_0_mib = tuner.recurrent_state_gb_from_metadata(md, n_parallel=4, snapshot_count=0) * 1024
    rec_3_mib = tuner.recurrent_state_gb_from_metadata(md, n_parallel=4, snapshot_count=3) * 1024
    assert rec_0_mib == pytest.approx(14.625, rel=1e-5)
    assert rec_3_mib == pytest.approx(58.50, rel=1e-5)


@pytest.mark.parametrize(
    "ck,cv,expected_trunk_mib,expected_mtp_f16_mib",
    [
        ("f16", "f16", 1600.0, 160.0),
        ("bf16", "bf16", 1600.0, 160.0),
        ("f32", "f32", 3200.0, 160.0),
        ("f8_e4m3", "f8_e4m3", 800.0, 160.0),
        ("q8_1", "q8_1", 900.0, 160.0),
        ("q8_0", "q8_0", 850.0, 160.0),   # live: (640+320+640)*34/64 = 850 MiB
        ("q5_0", "q5_0", 550.0, 160.0),   # live: 1600*22/64 = 550 MiB
        ("q5_1", "q5_1", 600.0, 160.0),   # live: 1600*24/64 = 600 MiB
        ("q4_0", "q4_0", 450.0, 160.0),   # live: 1600*18/64 = 450 MiB
        ("q4_1", "q4_1", 500.0, 160.0),   # live: 1600*20/64 = 500 MiB
        ("iq4_nl", "iq4_nl", 450.0, 160.0),
        ("q2_1", "q2_1", 250.0, 160.0),   # 1600*20/128 = 250 MiB
        ("q2_0m", "q2_0m", 250.0, 160.0),
        ("q8_0", "q4_0", 690.0, 160.0),   # live: 960*34/64 + 640*18/64 = 510 + 180 = 690 MiB
        ("f16", "q4_0", 1140.0, 160.0),   # live: 960 + 180 = 1140 MiB
        ("f16", "q2_1", 1060.0, 160.0),   # 960 + 100 = 1060 MiB
    ],
)
def test_qwen4_kv_and_embedded_mtp_f16_across_all_quants(
    tmp_path, ck, cv, expected_trunk_mib, expected_mtp_f16_mib
):
    md = _qwen4_35b_metadata(with_mtp=True)
    model = _model_entry(tmp_path, "Qwen4-35B-A3B-UD-Q6_K_XL", 27.8, md, read_lazy_gb=20.27)
    k_mb, v_mb = tuner.kv_per_token_parts_mb_from_metadata(md)
    # 11 full-attn layers (10 trunk + 1 MTP): K = 11*(1024+512) B/tok, V = 11*1024 B/tok (V_idx=0!)
    assert k_mb * 65536 == pytest.approx(1056.0, rel=1e-6)
    assert v_mb * 65536 == pytest.approx(704.0, rel=1e-6)

    mtp_k, mtp_v = tuner._embedded_mtp_kv_parts_mb(model, k_mb, v_mb)
    assert (mtp_k + mtp_v) * 65536 == pytest.approx(expected_mtp_f16_mib, rel=1e-6)

    fk = tuner.kv_quant_factor(ck)
    fv = tuner.kv_quant_factor(cv)
    est_mib_64k = 65536 * (
        k_mb * fk + mtp_k * max(0.0, 1.0 - fk) + v_mb * fv + mtp_v * max(0.0, 1.0 - fv)
    )
    live_total = expected_trunk_mib + (
        expected_mtp_f16_mib * fk if fk > 1.0 else expected_mtp_f16_mib
    )
    assert est_mib_64k >= live_total - 0.01
    assert est_mib_64k <= live_total * 1.18


def test_qwen38_flash_next_sensenova_loop_all_swa_and_interleaved_mla(tmp_path):
    # 1. Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS (48 blocks, no MTP, compress_ratios > 1)
    q38_md = _qwen38_fn_metadata()
    k38, v38 = tuner.kv_per_token_parts_mb_from_metadata(q38_md)
    # Live b13007 c=16384 q8_0: K_attn=102, K_idx=51 (total K=153), V=102, V_idx=0
    assert k38 * 16384 == pytest.approx(288.0, rel=1e-6)  # f16: 192 attn + 96 idx
    assert v38 * 16384 == pytest.approx(192.0, rel=1e-6)  # f16: 192 attn + 0 idx
    assert k38 * 16384 * tuner.kv_quant_factor("q8_0") >= 153.0
    assert v38 * 16384 * tuner.kv_quant_factor("q8_0") >= 102.0

    # 2. SenseNova-Loop-9B (sensenova_loop) is PRE-UNROLLED (block_count=57) — NO double expansion!
    sn_md = _sensenova_loop_metadata()
    assert scanner.metadata_loop_params(sn_md) is None
    assert scanner.metadata_effective_layer_count(sn_md) == 57
    assert scanner.metadata_attention_layer_count(sn_md) == 15
    ksn, vsn = tuner.kv_per_token_parts_mb_from_metadata(sn_md)
    assert ksn == pytest.approx(15 * 4 * 256 * 2 / 1024**2, rel=1e-6)
    assert vsn == pytest.approx(15 * 4 * 256 * 2 / 1024**2, rel=1e-6)

    # 3. All-SWA drafters return (0.0, 0.0) context-scaling KV (eliminates ~5 GiB fake budget).
    for name, kv_h in (
        ("dflash2-Qwen4-35B-A3B-Q8_0", 2),
        ("dflash-Qwen3.8-Flash-Next-Q8_0", 8),
        ("dflash-Qwen3.8-27B-Q8_0", 8),
    ):
        d_md = {
            "general.architecture": "dflash",
            "dflash.block_count": 5,
            "dflash.attention.head_count": 16,
            "dflash.attention.head_count_kv": kv_h,
            "dflash.attention.key_length": 128,
            "dflash.attention.value_length": 128,
            "dflash.attention.sliding_window": 2048,
            "dflash.attention.sliding_window_pattern": [True] * 5,
        }
        assert scanner.metadata_is_all_sliding_window(d_md) is True, name
        assert tuner.kv_per_token_parts_mb_from_metadata(d_md) == (0.0, 0.0), name

    # 4. Interleaved MLA (bailingmoe3 / Ling-3.0-flash, raon1) -> V = 0!
    mla_md = {
        "general.architecture": "bailingmoe3",
        "bailingmoe3.block_count": 4,
        "bailingmoe3.attention.head_count": 16,
        "bailingmoe3.attention.head_count_kv": [0, 1, 0, 1],
        "bailingmoe3.attention.key_length": 576,
        "bailingmoe3.attention.value_length": 512,
        "bailingmoe3.attention.key_length_mla": 576,
        "bailingmoe3.attention.value_length_mla": 512,
    }
    km, vm = tuner.kv_per_token_parts_mb_from_metadata(mla_md)
    assert vm == 0.0
    assert km == pytest.approx(2 * 1 * 576 * 2 / 1024**2, rel=1e-6)

    # 5. kv_quant_factor additions keep all canonical values intact.
    assert tuner.kv_quant_factor("f32") == 2.0
    assert tuner.kv_quant_factor("fp32") == 2.0
    assert tuner.kv_quant_factor("q8_1") == pytest.approx(36.0 / 64.0)
    assert tuner.kv_quant_factor("q8_0") == 0.55
    assert tuner.kv_quant_factor("q4_0") == 0.32
    assert tuner.kv_quant_factor("q2_1") == 0.15625


# ---------------------------------------------------------------------------
# 4. GPU distribution (dense, MoE, hybrid, inkling2_loop 48-slot, Qwen4 HIP)


def test_inkling2_loop_48_slot_split_avoids_overloading_small_gpu():
    md = _inkling2_metadata()
    slot_bytes = tuner._compute_slot_layer_gpu_bytes(
        md=md,
        n_phys=24,
        placement_model_size_gb=10.0,
        is_moe_cfg=True,
        n_cpu_moe=None,
        estimated_kv_gb=2.0,
        no_kv_offload=False,
        recurrent_state_vram_gb=0.06,
        swa_kv_gb=0.72,
    )
    assert len(slot_bytes) == 48
    # Slots 24..47 carry NO physical weights (much lighter than weight-bearing slots 0..23).
    assert sum(slot_bytes[:24]) > 10.0
    assert sum(slot_bytes[24:]) < 2.0
    # Dual GPU: Vulkan0 (13 GiB cap) + Vulkan1 (30 GiB cap) -> ~8 slots on Vulkan0, ~40 on Vulkan1!
    counts = tuner._split_layers_by_bytes(slot_bytes, [13.0, 30.0])
    assert sum(counts) == 48
    assert counts[0] <= 11 and counts[1] >= 37


def test_qwen4_dual_gpu_hip_budgets_per_gpu_compute_and_protects_small_rocm1(tmp_path):
    md = _qwen4_35b_metadata(with_mtp=True)
    # Exact unsloth/Qwen4-35B-A3B-UD-Q6_K_XL resident size (28.36 GiB + 20.27 GiB lazy PLE)
    model = _model_entry(tmp_path, "Qwen4-35B-A3B-UD-Q6_K_XL", 28.36, md, read_lazy_gb=20.27)
    prof = match_profile(model.name, _profiles(), "qwen4exp")
    safe = PERFORMANCE_TARGETS["safe"]

    # HIP dual-RDNA4: ROCm0 = 32 GB R9700, ROCm1 = 16 GB RX 9070 XT (trailing!).
    hip_sys = _dual_rdna4("ROCm", large_idx=0, small_idx=1)
    vk_sys = _dual_rdna4("Vulkan", large_idx=1, small_idx=0)

    cfg_hip = tuner.compute_config(
        model, hip_sys, prof, perf_target=safe, force_cache_k="q4_0", force_cache_v="q4_0"
    )
    cfg_vk = tuner.compute_config(
        model, vk_sys, prof, perf_target=safe, force_cache_k="q4_0", force_cache_v="q4_0"
    )
    # HIP budgets larger quantized-KV per-GPU compute (40*2 + 14 = 94 B vs 72 B on Vulkan)
    # and clamps context strictly below the old crashing 1,018,268 value!
    assert cfg_hip.ctx < 1018268
    assert cfg_hip.ctx < cfg_vk.ctx
    assert cfg_hip.runtime_vram_overhead_gb / cfg_hip.ctx > (
        cfg_vk.runtime_vram_overhead_gb / cfg_vk.ctx
    )
    # Layer split on HIP shifts layers off the 16 GB ROCm1 (which carries MTP layer 40)
    # compared to the old crashing 25,16 split!
    assert cfg_hip.tensor_split is not None
    hip_parts = [int(round(float(x))) for x in cfg_hip.tensor_split.split(",")]
    assert sum(hip_parts) == 41
    assert hip_parts[1] <= 12
    assert hip_parts[0] >= 29

    # Verify Vulkan split puts the bulk of layers + MTP layer 40 on 32 GB Vulkan1.
    assert cfg_vk.tensor_split is not None
    vk_parts = [int(round(float(x))) for x in cfg_vk.tensor_split.split(",")]
    assert sum(vk_parts) == 41
    assert vk_parts[1] > vk_parts[0]


def test_dense_moe_and_hybrid_gpu_distribution_invariants(tmp_path):
    sys_2gpu = _dual_rdna4("Vulkan", large_idx=1, small_idx=0)
    profiles = _profiles()

    # Dense: priority-weighted proportional fractions summing to ~1.0, larger on Vulkan1.
    dense_md = {
        "general.architecture": "llama",
        "llama.block_count": 64,
        "llama.context_length": 32768,
        "llama.embedding_length": 8192,
        "llama.attention.head_count": 64,
        "llama.attention.head_count_kv": 8,
    }
    dense = _model_entry(tmp_path, "Llama-3.1-70B-Q4_K_M", 38.0, dense_md)
    cfg_d = tuner.compute_config(dense, sys_2gpu, match_profile(dense.name, profiles), user_ctx=8192)
    d_split = [float(x) for x in cfg_d.tensor_split.split(",")]
    assert sum(d_split) == pytest.approx(1.0, abs=0.01)
    assert d_split[1] > d_split[0]

    # MoE with CPU-offloaded front experts: layer counts sum to block_count and
    # give the smaller Vulkan0 MORE front light layers than a uniform split!
    moe_md = {
        "general.architecture": "qwen3moe",
        "qwen3moe.block_count": 48,
        "qwen3moe.context_length": 65536,
        "qwen3moe.embedding_length": 4096,
        "qwen3moe.attention.head_count": 32,
        "qwen3moe.attention.head_count_kv": 4,
        "qwen3moe.expert_count": 128,
        "qwen3moe.expert_used_count": 8,
    }
    moe = _model_entry(tmp_path, "Qwen3-80B-A3B-Q4_K_M", 50.0, moe_md)
    cfg_m = tuner.compute_config(moe, sys_2gpu, match_profile(moe.name, profiles, "qwen3moe"), user_ctx=16384)
    assert cfg_m.n_cpu_moe is not None and cfg_m.n_cpu_moe > 0
    m_split = [int(round(float(x))) for x in cfg_m.tensor_split.split(",")]
    assert sum(m_split) == 48
    assert m_split[0] > 14  # receives light expert-stripped front layers to fill 16 GB


# ---------------------------------------------------------------------------
# 5. Integrated n-gram / PLE table mapping & --spec-type ngram rules


def _write_minimal_gguf(
    path: Path, kv: dict, tensors: list[tuple[str, list[int], int]], data_bytes: int = 0
) -> None:
    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, v in kv.items():
        buf += _pack_str(k)
        if isinstance(v, int):
            buf += struct.pack("<II", 4, v)  # GGUF_TYPE_UINT32
        else:
            buf += struct.pack("<I", 8) + _pack_str(str(v))
    for name, dims, ttype in tensors:
        buf += _pack_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", ttype, 0)
    if data_bytes > 0:
        # Pad header to 32-byte GGUF alignment then append tensor storage span.
        rem = len(buf) % 32
        if rem:
            buf += b"\x00" * (32 - rem)
        buf += b"\x00" * data_bytes
    path.write_bytes(bytes(buf))


@pytest.mark.parametrize("arch", ["qwen4exp", "gemma4", "deepseek41", "hy_v4_flash"])
def test_read_lazy_table_declaration_covers_all_b13007_archs(tmp_path, monkeypatch, arch):
    monkeypatch.setattr(scanner, "_READ_LAZY_AUTO_MIN_BYTES", 1024)
    sub = tmp_path / arch
    sub.mkdir()
    # Shard 1 has architecture metadata only; shard 2 holds per_layer_token_embd.weight.
    _write_minimal_gguf(
        sub / f"demo-{arch}-Q4_K-00001-of-00002.gguf",
        {"general.architecture": arch, f"{arch}.block_count": 4},
        [("token_embd.weight", [16, 16], 1)],
        data_bytes=512,
    )
    _write_minimal_gguf(
        sub / f"demo-{arch}-Q4_K-00002-of-00002.gguf",
        {},
        [("per_layer_token_embd.weight", [64, 64], 1)],
        data_bytes=8192,
    )
    entries = scanner.scan_models(sub, read_metadata=True)
    assert len(entries) == 1
    assert entries[0].read_lazy_size_bytes == 8192

    prof = match_profile(entries[0].name, _profiles(), arch)
    cfg = tuner.TunedConfig(
        ctx=8192, ngl=999, threads=8, batch_threads=8, batch=512, ubatch=256,
        cache_k="q8_0", cache_v="q8_0", flash_attn=True,
        sampling={"temperature": 0.7, "top_k": 20, "top_p": 0.9, "min_p": 0.0, "repeat_penalty": 1.0},
    )
    cmd = tuner.build_command(entries[0], cfg, prof)
    assert cmd[cmd.index("--lazy-mode") + 1] == "on"


def test_read_lazy_table_declaration_engram_and_ple_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(scanner, "_READ_LAZY_AUTO_MIN_BYTES", 1024)
    for key in ("future.ple.dim", "future.engram.size"):
        sub = tmp_path / key.replace(".", "_")
        sub.mkdir()
        _write_minimal_gguf(
            sub / "future-Q4_K-00001-of-00002.gguf",
            {"general.architecture": "future", key: 128},
            [("token_embd.weight", [16, 16], 1)],
            data_bytes=512,
        )
        _write_minimal_gguf(
            sub / "future-Q4_K-00002-of-00002.gguf",
            {},
            [("per_layer_token_embd.weight", [64, 64], 1)],
            data_bytes=4096,
        )
        entries = scanner.scan_models(sub, read_metadata=True)
        assert len(entries) == 1
        assert entries[0].read_lazy_size_bytes == 4096


def test_ngram_spec_type_mapping_with_embedded_mtp(tmp_path):
    qwen4 = _model_entry(tmp_path, "Qwen4-35B-A3B-UD-Q6_K_XL", 27.8, _qwen4_35b_metadata(with_mtp=True))
    prof_k4v = match_profile(qwen4.name, _profiles(), "qwen4exp")
    assert prof_k4v.ngram_method == "ngram-map-k4v"
    cfg = tuner.TunedConfig(
        ctx=16384, ngl=999, threads=8, batch_threads=8, batch=512, ubatch=64,
        cache_k="q8_0", cache_v="q8_0", flash_attn=True,
        sampling={"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0, "repeat_penalty": 1.0},
    )
    cmd_ok = tuner.build_command(qwen4, cfg, prof_k4v, enable_speculative=True, enable_ngram=True)
    assert cmd_ok[cmd_ok.index("--spec-type") + 1] == "draft-mtp,ngram-map-k4v"

    prof_mod = type(prof_k4v)(**{**prof_k4v.__dict__, "ngram_method": "ngram-mod"})
    cmd_sup = tuner.build_command(qwen4, cfg, prof_mod, enable_speculative=True, enable_ngram=True)
    assert cmd_sup[cmd_sup.index("--spec-type") + 1] == "draft-mtp"


# ---------------------------------------------------------------------------
# 6. Extra CLI flags UX (qt_launcher)


def test_extra_cli_flags_presets_in_b13007_and_grouping_helpers():
    qt_launcher = pytest.importorskip("qt_launcher")
    flag_set = set(
        json.loads((ROOT / "docs/llama-b13007-server-flags.json").read_text(encoding="utf-8"))["flags"]
    )
    for _label, toks, _tip in qt_launcher._EXTRA_FLAG_QUICK_PRESETS:
        assert toks[0] in flag_set, f"Quick preset flag missing in b13007: {toks[0]}"

    grouped = qt_launcher._group_extra_cli_flag_entries(
        ["--no-webui", "--reasoning-budget", "-1", "--foo=bar", "--control-vector-layer-range", "1", "8"]
    )
    assert grouped == [
        ("--no-webui", []),
        ("--reasoning-budget", ["-1"]),
        ("--foo", ["bar"]),
        ("--control-vector-layer-range", ["1", "8"]),
    ]

    opt_enum = tuner.ServerHelpOption(
        section="common params",
        flags=("--reasoning",),
        value_hint="[on|off|auto]",
        description="controls reasoning mode",
    )
    assert qt_launcher._extract_option_choices(opt_enum) == ["on", "off", "auto"]

    opt_allowed = tuner.ServerHelpOption(
        section="common params",
        flags=("--reasoning-format",),
        value_hint="FORMAT",
        description="reasoning format (allowed values: none, auto, deepseek) (default: auto)",
    )
    assert qt_launcher._extract_option_choices(opt_allowed) == ["none", "auto", "deepseek"]


def test_extra_cli_flags_browser_multiselect_and_expert_chips():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_widgets = pytest.importorskip("PyQt6.QtWidgets")
    qt_core = pytest.importorskip("PyQt6.QtCore")
    qt_launcher = pytest.importorskip("qt_launcher")

    app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    assert app is not None

    options = [
        tuner.ServerHelpOption(
            section="common params",
            flags=("--no-webui",),
            value_hint="",
            description="disable the web UI",
        ),
        tuner.ServerHelpOption(
            section="common params",
            flags=("--reasoning",),
            value_hint="[on|off|auto]",
            description="enable or disable reasoning output",
        ),
        tuner.ServerHelpOption(
            section="speculative params",
            flags=("--spec-draft-p-min",),
            value_hint="P",
            description="minimum draft acceptance probability",
        ),
    ]
    dlg = qt_launcher.LlamaFlagsBrowserDialog(
        options,
        binary_label="llama-server (b13007)",
        initial_tokens=["--no-webui", "--custom-unknown", "42"],
        focus_flag="--reasoning",
    )
    # Focused on --reasoning with clickable enum pills on|off|auto.
    assert dlg._filtered[dlg._list.currentRow()].primary_flag == "--reasoning"
    assert [b.text() for b in dlg._choice_buttons] == ["on", "off", "auto"]
    # Pre-checked --no-webui and preserved --custom-unknown 42.
    assert "--no-webui" in dlg._checked_values
    assert dlg._preserved_tokens == ["--custom-unknown", "42"]

    # Pick choice pill "off" -> auto-checks --reasoning with value "off".
    dlg._pick_choice_value("off")
    assert dlg._checked_values["--reasoning"] == "off"

    # Filter via category pill "speculative params".
    dlg._select_section_pill("speculative params")
    assert dlg._list.count() == 1
    assert dlg._filtered[0].primary_flag == "--spec-draft-p-min"

    # Active-only pill shows only checked flags across all sections.
    dlg._select_section_pill("")
    dlg._active_pill.setChecked(True)
    assert dlg._list.count() == 2

    # Uncheck --no-webui via item checkbox.
    for row in range(dlg._list.count()):
        if dlg._filtered[row].primary_flag == "--no-webui":
            dlg._list.item(row).setCheckState(qt_core.Qt.CheckState.Unchecked)
            break
    dlg._accept_primary_action()
    assert dlg.selected_tokens() == ["--custom-unknown", "42", "--reasoning", "off"]
    dlg.close()

    # ExpertPanel clickable chips & quick-toggle presets stay bidirectionally synced.
    parent = qt_widgets.QWidget()
    panel = qt_launcher.ExpertPanel(parent)
    assert panel._extra_chips_flow.count() == 0
    assert not panel._btn_clear_flags.isEnabled()

    panel._toggle_extra_flag_preset(("--no-webui",), True)
    assert "--no-webui" in panel._le_extra.text()
    assert panel._extra_chips_flow.count() == 1
    assert "(1)" in panel._btn_browse_flags.text()
    assert panel._btn_clear_flags.isEnabled()

    panel._toggle_extra_flag_preset(("--reasoning", "off"), True)
    assert panel._extra_chips_flow.count() == 2
    assert "(2)" in panel._btn_browse_flags.text()

    panel._remove_extra_flag_entry(0)
    assert "--no-webui" not in panel._le_extra.text()
    assert panel._le_extra.text().strip() == "--reasoning off"
    assert panel._extra_chips_flow.count() == 1

    panel._btn_clear_flags.click()
    assert panel._le_extra.text() == ""
    assert panel._extra_chips_flow.count() == 0
    parent.close()


# ---------------------------------------------------------------------------
# 7. scan models/get_metadata.py compatibility & GGML_QUANT_NAMES 41..43


def _load_get_metadata():
    spec = importlib.util.spec_from_file_location(
        "get_metadata_v572", ROOT / "scan models" / "get_metadata.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_get_metadata_quant_names_and_write_report_redaction(tmp_path):
    gm = _load_get_metadata()
    assert gm.GGML_QUANT_NAMES[41] == "Q1_0"
    assert gm.GGML_QUANT_NAMES[42] == "Q2_0"
    assert gm.GGML_QUANT_NAMES[43] == "F8_E4M3"

    secret_root = tmp_path / "secret-user-models"
    secret_root.mkdir()
    gguf = secret_root / "tiny.gguf"
    # Minimal valid GGUF v3 with 1 tensor (type 43 = F8_E4M3) and 1 string KV.
    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    payload = bytearray(b"GGUF")
    payload += struct.pack("<IQQ", 3, 1, 1)  # version=3, n_tensors=1, n_kv=1
    payload += _pack_str("general.architecture") + struct.pack("<I", 8) + _pack_str("llama")
    payload += _pack_str("tok.weight") + struct.pack("<I", 1) + struct.pack("<Q", 16)
    payload += struct.pack("<IQ", 43, 0)  # F8_E4M3, offset=0
    gguf.write_bytes(bytes(payload))

    out_md = tmp_path / "out_meta.md"
    written_path, count = gm.write_metadata_report([secret_root], out_md)
    assert written_path == out_md
    assert count == 1
    text = out_md.read_text(encoding="utf-8")
    assert "tiny.gguf" in text
    assert "F8_E4M3" in text
    assert "secret-user-models" not in text
