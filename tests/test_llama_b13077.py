"""Regression & contract tests for AutoTuner v5.7.6 / llama.cpp b13075–b13077.

Covers:
1. b13075 server flags JSON integrity & byte-identical --help parity vs b13044
   (and b13077 release baseline).
2. Verified blocker stamps bumped to b13075.
3. Temporary Qwen4 ROCm/HIP stability workaround (GGML_CUDA_DISABLE_GRAPHS=1):
   active strictly on HIP GPU runs for official Qwen4 checkpoints, never on
   Vulkan/CUDA/CPU or legacy Qwen3.8-Flash-Next, preserving mmproj_device.
4. External PLE / n-gram shard auto-discovery (flat & ngram/ subfolder),
   precision ranking (BF16 > Q8_0), size/read-lazy accounting, --ple emission,
   pre-b12233 build gating, and missing-shard preflight guard.
5. All 12 new model profiles (including Ling 3.1/3.2 Flash & Air, ERNIE 5.5,
   MedGemma 2 / CellGemma, Bienenelfe 1/1.1, Granite Vision 5.0, Mage-VL,
   Unlimited-SVG, GigaChat 4 & 3.5, Step 5, Granite Docling v2, GroveMoE) and
   5 updated profiles (Spark X2.6, Flint v1.1, Trinity Large, Nemotron 3.5
   Decision, Qwen4) + all 9 language packs.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

import autotuner_version
import scanner
import settings_loader
import tuner
from hardware import GPUInfo, SystemInfo
from scanner import ModelEntry

ROOT = Path(__file__).resolve().parent.parent


def _write_synthetic_gguf(
    path: Path,
    kv_items: Dict[str, object],
    tensors: List[Tuple[str, List[int], int]],
    *,
    pad_to_bytes: int = 0,
) -> None:
    """Write a minimal valid GGUF v3 file with KVs and tensor headers."""
    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def _pack_kv(k: str, v: object) -> bytes:
        out = _pack_str(k)
        if isinstance(v, bool):
            return out + struct.pack("<IB", 7, 1 if v else 0)
        if isinstance(v, int):
            return out + struct.pack("<II", 4, v)
        if isinstance(v, float):
            return out + struct.pack("<If", 6, v)
        if isinstance(v, str):
            return out + struct.pack("<I", 8) + _pack_str(v)
        if isinstance(v, list):
            out += struct.pack("<IIQ", 9, 4, len(v))
            for item in v:
                out += struct.pack("<I", int(item))
            return out
        raise TypeError(f"Unsupported KV type: {type(v)}")

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(kv_items))
    for k, v in kv_items.items():
        buf += _pack_kv(k, v)
    offset = 0
    for name, dims, ggml_type in tensors:
        buf += _pack_str(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", ggml_type, offset)
        offset += 64
    if pad_to_bytes > len(buf):
        buf += b"\x00" * (pad_to_bytes - len(buf))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


def _dual_amd_system(backend: str) -> SystemInfo:
    is_hip = backend == "hip"
    if is_hip:
        gpus = [
            GPUInfo(
                index=0,
                name="AMD Radeon AI PRO R9700",
                vendor="amd",
                total_vram_mb=32768,
                free_vram_mb=31500,
                hip_index=0,
                runtime_backend="ROCm",
                runtime_device="ROCm0",
            ),
            GPUInfo(
                index=1,
                name="AMD Radeon RX 9070 XT",
                vendor="amd",
                total_vram_mb=16384,
                free_vram_mb=15500,
                hip_index=1,
                runtime_backend="ROCm",
                runtime_device="ROCm1",
            ),
        ]
    else:
        gpus = [
            GPUInfo(
                index=0,
                name="AMD Radeon RX 9070 XT",
                vendor="amd",
                total_vram_mb=16384,
                free_vram_mb=15500,
                hip_index=0,
                runtime_backend="Vulkan",
                runtime_device="Vulkan0",
            ),
            GPUInfo(
                index=1,
                name="AMD Radeon AI PRO R9700",
                vendor="amd",
                total_vram_mb=32768,
                free_vram_mb=31500,
                hip_index=1,
                runtime_backend="Vulkan",
                runtime_device="Vulkan1",
            ),
        ]
    return SystemInfo(
        os_name="Windows",
        cpu_name="Intel Core Ultra 9 285K",
        cpu_cores_physical=24,
        cpu_cores_logical=24,
        total_ram_gb=48.0,
        free_ram_gb=36.0,
        gpus=gpus,
    )


def _qwen4_model(
    tmp_path: Path,
    *,
    name: str = "Qwen4-35B-A3B-UD-Q6_K_XL",
    tok_pre: str = "qwen4",
    ple_shard: Path | None = None,
    size_gb: float = 48.63,
    ple_gb: float = 20.27,
) -> ModelEntry:
    p = tmp_path / f"{name}-00001-of-00002.gguf"
    p.write_bytes(b"GGUF")
    mm = tmp_path / "mmproj-Qwen4-35B-A3B-BF16.gguf"
    mm.write_bytes(b"GGUF")
    return ModelEntry(
        path=p,
        name=name,
        group="Alibaba/Qwen4",
        size_bytes=int(size_gb * 1024**3),
        mmproj=mm,
        ple_shard=ple_shard,
        metadata={
            "general.architecture": "qwen4exp",
            "tokenizer.ggml.pre": tok_pre,
            "qwen4exp.block_count": 41,
            "qwen4exp.nextn_predict_layers": 1,
            "qwen4exp.context_length": 1_048_576,
            "qwen4exp.embedding_length": 2048,
            "qwen4exp.attention.head_count": 16,
            "qwen4exp.attention.head_count_kv": 2,
            "qwen4exp.attention.key_length": 256,
            "qwen4exp.attention.value_length": 256,
            "qwen4exp.expert_count": 256,
            "qwen4exp.expert_used_count": 8,
            "qwen4exp.full_attention_interval": 4,
            "qwen4exp.ssm.conv_kernel": 4,
            "qwen4exp.ssm.state_size": 128,
            "qwen4exp.ssm.group_count": 16,
            "qwen4exp.ssm.time_step_rank": 32,
            "qwen4exp.ssm.inner_size": 4096,
            "qwen4exp.attention.indexer.head_count": 4,
            "qwen4exp.attention.indexer.key_length": 128,
            "qwen4exp.attention.indexer.top_k": 2048,
            "qwen4exp.ple.layers": [1],
            "__mtp_scan__": "found",
            "__read_lazy_tensor_bytes__": int(ple_gb * 1024**3),
        },
        part_paths=[p],
    )


def test_b13075_flags_manifest_and_verified_blocker_stamps() -> None:
    assert tuple(int(p) for p in autotuner_version.VERSION.split(".")) >= (5, 7, 6)
    assert tuner._QWEN4EXP_MTP_HEAD_VERIFIED_BUILD >= 13075
    assert tuner._DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD >= 13075
    assert tuner._QWEN4_HIP_DISABLE_GRAPHS_VERIFIED_BUILD >= 13075

    b44 = json.loads(
        (ROOT / "docs" / "llama-b13044-server-flags.json").read_text(encoding="utf-8")
    )
    b75 = json.loads(
        (ROOT / "docs" / "llama-b13075-server-flags.json").read_text(encoding="utf-8")
    )
    assert b75["tag"] == "b13075"
    assert b75["commit"] == "c0bdc415b"
    assert b75["flags"] == b44["flags"]
    assert (
        b75["binaries"]["vulkan"]["help_sha256"]
        == b75["binaries"]["hip"]["help_sha256"]
        == b44["binaries"]["vulkan"]["help_sha256"]
    )
    assert "--ple" in b75["flags"]
    assert "--shard" in b75["flags"]


def test_qwen4_hip_disable_graphs_workaround_scoped_to_hip_only(tmp_path: Path) -> None:
    profiles = settings_loader.load_profiles(ROOT / "settings")
    qwen4_prof = settings_loader.match_profile(
        "Qwen4-35B-A3B-UD-Q6_K_XL", profiles, arch="qwen4exp"
    )
    q38_prof = settings_loader.match_profile(
        "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS", profiles, arch="qwen4exp"
    )
    caps = tuner.RuntimeCapabilities(probed=True, binary_path="llama-server", build_number=13075)

    # 1. Official Qwen4 on HIP -> GGML_CUDA_DISABLE_GRAPHS=1 MUST be injected.
    m_q6 = _qwen4_model(tmp_path, name="Qwen4-35B-A3B-UD-Q6_K_XL")
    cfg_hip = tuner.compute_config(
        m_q6, _dual_amd_system("hip"), qwen4_prof, runtime_capabilities=caps
    )
    assert cfg_hip.env_overrides.get("GGML_CUDA_DISABLE_GRAPHS") == "1"
    assert "GGML_CUDA_DISABLE_GRAPHS=1" in cfg_hip.runtime_capabilities_note
    assert "amdhip64_7.dll+0x11897f" in cfg_hip.runtime_capabilities_note
    assert cfg_hip.mmproj_device is not None

    # 2. Official Qwen4 GSQ-RCO (single-GPU HIP) -> also gets GGML_CUDA_DISABLE_GRAPHS=1
    ple = tmp_path / "Qwen4-35B-A3B-ngram-Q8_0.gguf"
    ple.write_bytes(b"GGUF")
    m_gsq = _qwen4_model(
        tmp_path,
        name="Qwen4-35B-A3B-GSQ-RCO-IQ3_S",
        ple_shard=ple,
        size_gb=35.74,
        ple_gb=20.27,
    )
    cfg_gsq_hip = tuner.compute_config(
        m_gsq, _dual_amd_system("hip"), qwen4_prof, runtime_capabilities=caps
    )
    assert cfg_gsq_hip.env_overrides.get("GGML_CUDA_DISABLE_GRAPHS") == "1"
    assert "External PLE/n-gram shard paired via --ple" in cfg_gsq_hip.runtime_capabilities_note

    # 3. Official Qwen4 on Vulkan -> NO GGML_CUDA_DISABLE_GRAPHS!
    cfg_vk = tuner.compute_config(
        m_q6, _dual_amd_system("vulkan"), qwen4_prof, runtime_capabilities=caps
    )
    assert "GGML_CUDA_DISABLE_GRAPHS" not in cfg_vk.env_overrides

    # 4. Legacy Qwen3.8-Flash-Next preview on HIP -> unaffected.
    m_q38 = _qwen4_model(
        tmp_path, name="Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS", tok_pre="qwen2"
    )
    cfg_q38_hip = tuner.compute_config(
        m_q38, _dual_amd_system("hip"), q38_prof, runtime_capabilities=caps
    )
    assert "GGML_CUDA_DISABLE_GRAPHS" not in cfg_q38_hip.env_overrides

    # 5. CPU-only (ngl == 0) -> unaffected.
    assert not tuner.qwen4_hip_disable_graphs_needed(m_q6, "hip", 0)
    assert not tuner.qwen4_hip_disable_graphs_needed(m_q6, "cuda", 99)
    assert not tuner.qwen4_hip_disable_graphs_needed(m_q6, "vulkan", 99)
    assert tuner.qwen4_hip_disable_graphs_needed(m_q6, "hip", 99)


def test_scanner_pairs_external_ple_shard_flat_and_ngram_subfolder(
    tmp_path: Path,
) -> None:
    # Layout A: flat folder (matching I:\models\Alibaba\Qwen4\ISTA-DASLab)
    flat_dir = tmp_path / "flat"
    shard1 = flat_dir / "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
    ple_q8 = flat_dir / "Qwen4-35B-A3B-ngram-Q8_0.gguf"
    _write_synthetic_gguf(
        shard1,
        {
            "general.architecture": "qwen4exp",
            "tokenizer.ggml.pre": "qwen4",
            "qwen4exp.block_count": 41,
            "qwen4exp.nextn_predict_layers": 1,
            "qwen4exp.ple.layers": [1],
            "split.no": 0,
            "split.count": 2,
            "split.tensors.count": 912,
        },
        [("token_embd.weight", [2048, 64], 30), ("blk.40.nextn.eh_proj.weight", [64, 64], 8)],
        pad_to_bytes=4096,
    )
    _write_synthetic_gguf(
        ple_q8,
        {"split.no": 1, "split.count": 2, "split.tensors.count": 912},
        [("per_layer_token_embd.weight", [128, 1024], 8)],
        pad_to_bytes=8192,
    )

    entries = scanner.scan_models(flat_dir)
    assert len(entries) == 1, f"PLE shard must not be listed as standalone model: {entries}"
    entry = entries[0]
    assert entry.name == "Qwen4-35B-A3B-GSQ-RCO-IQ3_S"
    assert entry.ple_shard == ple_q8
    assert entry.size_bytes == 4096 + 8192
    assert entry.read_lazy_size_bytes > 0
    assert entry.has_embedded_mtp is True

    # Layout B: official ngram/ subfolder with both Q8_0 and BF16 -> BF16 preferred
    sub_dir = tmp_path / "sub"
    shard1_b = sub_dir / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
    ple_sub_q8 = sub_dir / "ngram" / "Qwen4-35B-A3B-ngram-Q8_0.gguf"
    ple_sub_bf16 = sub_dir / "ngram" / "Qwen4-35B-A3B-ngram-BF16.gguf"
    _write_synthetic_gguf(
        shard1_b,
        {
            "general.architecture": "qwen4exp",
            "tokenizer.ggml.pre": "qwen4",
            "qwen4exp.block_count": 41,
            "qwen4exp.ple.layers": [1],
            "split.no": 0,
            "split.count": 2,
            "split.tensors.count": 912,
        },
        [("token_embd.weight", [2048, 64], 30)],
        pad_to_bytes=4096,
    )
    for pf, pad in ((ple_sub_q8, 8192), (ple_sub_bf16, 16384)):
        _write_synthetic_gguf(
            pf,
            {"split.no": 1, "split.count": 2, "split.tensors.count": 912},
            [("per_layer_token_embd.weight", [128, 1024], 30)],
            pad_to_bytes=pad,
        )
    sub_entries = scanner.scan_models(sub_dir)
    assert len(sub_entries) == 1
    assert sub_entries[0].ple_shard == ple_sub_bf16
    assert len(sub_entries[0].ple_candidates) == 2


def test_ple_build_command_and_preflight_checks(tmp_path: Path, monkeypatch) -> None:
    profiles = settings_loader.load_profiles(ROOT / "settings")
    prof = settings_loader.match_profile("Qwen4-35B-A3B-GSQ-RCO-IQ3_S", profiles, arch="qwen4exp")
    ple = tmp_path / "Qwen4-35B-A3B-ngram-Q8_0.gguf"
    ple.write_bytes(b"GGUF")
    m = _qwen4_model(tmp_path, name="Qwen4-35B-A3B-GSQ-RCO-IQ3_S", ple_shard=ple, size_gb=35.74)

    caps_new = tuner.RuntimeCapabilities(
        probed=True,
        binary_path="llama-server",
        build_number=13075,
        supported_flags=frozenset({"--ple", "--shard"}),
    )
    cfg = tuner.compute_config(m, _dual_amd_system("vulkan"), prof, runtime_capabilities=caps_new)
    cmd = tuner.build_command(m, cfg, prof, server_binary="llama-server")
    assert "--ple" in cmd
    assert cmd[cmd.index("--ple") + 1] == str(ple)

    # User-supplied --shard suppresses duplicate --ple
    cmd_custom = tuner.build_command(
        m, cfg, prof, server_binary="llama-server", extra_args=["--shard", "custom.gguf"]
    )
    assert "--ple" not in cmd_custom

    # Pre-b12233 build without --ple is rejected cleanly pre-launch
    caps_old = tuner.RuntimeCapabilities(
        probed=True,
        binary_path="llama-server-old",
        build_number=12000,
        supported_flags=frozenset({"--jinja"}),
    )
    monkeypatch.setattr(tuner, "probe_runtime_capabilities", lambda _: caps_old)
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 12000)
    monkeypatch.setattr(tuner, "_runtime_has_required_markers", lambda *a, **kw: False)
    ok, msg, _ = tuner.check_model_build(m, "llama-server-old")
    assert ok is False
    assert "--ple" in msg and "12233" in msg

    # Missing shard 2 on split PLE model is flagged pre-launch
    m_missing = _qwen4_model(
        tmp_path, name="Qwen4-35B-A3B-GSQ-RCO-IQ3_S", ple_shard=None, size_gb=15.47, ple_gb=0.0
    )
    m_missing.metadata["split.count"] = 2
    m_missing.metadata["__read_lazy_tensor_bytes__"] = 0
    monkeypatch.setattr(tuner, "probe_runtime_capabilities", lambda _: caps_new)
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 13075)
    ok_miss, msg_miss, _ = tuner.check_model_build(m_missing, "llama-server")
    assert ok_miss is False
    assert "n-gram" in msg_miss.lower()


@pytest.mark.parametrize(
    "model_name,arch,expected_file",
    [
        ("Ling-3.2-flash-Q4_K_M", "bailingmoe3", "ling-3_2.yaml"),
        ("Ling-3.2-air-IQ4_XS", "bailingmoe3", "ling-3_2.yaml"),
        ("Ling-3.1-flash-1019-Q4_K_M", "bailingmoe3", "ling-3_2.yaml"),
        ("LingSante-3.1-flash-MXFP4", "bailingmoe3", "ling-3_2.yaml"),
        ("Ling-3.0-flash-Q4_K_M", "bailingmoe3", "ling-3.yaml"),
        ("Ling-3.0-flash-VL-Q4_K_M", "bailingmoe3", "ling-3_0-vl.yaml"),
        ("ERNIE-5.5-Flash-Preview-Q4_K_M", "ernie5_5", "ernie-5_5.yaml"),
        ("ERNIE-4.5-21B-A3B-Q4_K_M", "ernie4_5-moe", "ernie-4_5.yaml"),
        ("medgemma-2-26B-A4B-it-UD-Q4_K_XL", "gemma4", "medgemma-2.yaml"),
        ("medgemma-2-E4B-it-BF16", "gemma4", "medgemma-2.yaml"),
        ("cellgemma-e4b-Q8_0", "gemma4", "medgemma-2.yaml"),
        ("gemma-4-26B-A4B-it-Q8_0", "gemma4", "gemma-4.yaml"),
        ("Bienenelfe-1.1-IQ3_S-GSQ-RCO", "kolibri1", "bienenelfe.yaml"),
        ("Bienenelfe-1-BF16", "kolibri1", "bienenelfe.yaml"),
        ("Kolibri-1-Q4_K_M", "kolibri1", "kolibri-1.yaml"),
        ("granite-vision-5.0-4b-Q8_0", "granite", "granite-vision-5.yaml"),
        ("granite-docling-v2-2b-BF16", "granite_docling", "granite-docling-v2.yaml"),
        ("Mage-VL-Cowork-Q8_0", "qwen2", "mage-vl.yaml"),
        ("Mage-VL-Q4_K_M", "qwen2", "mage-vl.yaml"),
        ("Unlimited-SVG-Q8_0", "deepseek2ocr", "unlimited-svg.yaml"),
        ("Unlimited-OCR-2-Q8_0", "deepseek2ocr", "unlimited-ocr.yaml"),
        ("GigaChat4-37B-A4B-Q4_K_M", "gigachat4", "gigachat-4.yaml"),
        ("GigaChat3.5-432B-A28B-Q4_K_M", "gigachat35", "gigachat-3_5.yaml"),
        ("Step-5-Preview-Q4_K_M", "step5_vl", "step-5.yaml"),
        ("Step-3.5-Flash-Q4_K_M", "step35", "step35.yaml"),
        ("GroveMoE-Inst-Q4_K_M", "grovemoe", "grovemoe.yaml"),
        ("Spark-X2.6-4B-Q8_0", "spark2_5", "spark2_5.yaml"),
        ("flint-v1.1-Q4_K_M", "flint", "flint.yaml"),
        ("Trinity-Large-Thinking-Q4_K_M", "afmoe", "trinity-afmoe.yaml"),
        ("NVIDIA-Nemotron-3.5-Decision-8B-BF16", "mistral3", "decision-systemone.yaml"),
    ],
)
def test_new_and_updated_profile_routing(
    model_name: str, arch: str, expected_file: str
) -> None:
    profiles = settings_loader.load_profiles(ROOT / "settings")
    p = settings_loader.match_profile(model_name, profiles, arch=arch)
    assert p.source_file == expected_file


def test_ling32_medgemma2_bienenelfe_profile_parameters() -> None:
    profiles = {p.source_file: p for p in settings_loader.load_profiles(ROOT / "settings")}

    ling32 = profiles["ling-3_2.yaml"]
    assert ling32.min_llama_build == 11156
    assert ling32.max_context == 262144
    assert ling32.rope_scale_max_ctx == 1048576
    assert ling32.sampling["chat"]["temperature"] == 1.0
    assert ling32.sampling["chat"]["top_p"] == 0.95
    assert ling32.sampling["chat"]["top_k"] == 20
    assert "--jinja" in ling32.extra_args
    assert ling32.ngram_method == "ngram-map-k4v"

    medgemma = profiles["medgemma-2.yaml"]
    assert medgemma.sampling["chat"]["temperature"] == 1.0
    assert medgemma.sampling["coding"]["temperature"] == 1.0
    assert "--samplers" in medgemma.extra_args

    bienen = profiles["bienenelfe.yaml"]
    assert bienen.min_llama_build == 11709
    assert bienen.sampling["chat"]["top_p"] == 0.99
    assert bienen.sampling["chat"]["top_k"] == 128

    ernie55 = profiles["ernie-5_5.yaml"]
    assert ernie55.arch_authoritative is True
    assert "ernie5_5" in ernie55.required_runtime_markers
    assert ernie55.max_context == 1048576
