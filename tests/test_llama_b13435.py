"""Regression tests for llama.cpp b13435 compatibility, Aion, and DeepSeek-V4.1-Flash tuning."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from hardware import GPUInfo, StorageInfo, SystemInfo
import scanner
from settings_loader import load_profiles, match_profile
from test_smoke import _fake_model_md
import tuner


ROOT = Path(__file__).resolve().parent.parent
SETTINGS_DIR = ROOT / "settings"


def _dual_rdna4_system(
    *,
    os_name: str = "Windows",
    backend: str = "ROCm",
    free_ram_gb: float = 30.0,
) -> SystemInfo:
    if backend == "Vulkan":
        gpus = [
            GPUInfo(
                index=0,
                name="AMD Radeon RX 9070 XT",
                vendor="amd",
                total_vram_mb=16304,
                free_vram_mb=15400,
                hip_index=0,
                runtime_backend="Vulkan",
                runtime_device="Vulkan0",
            ),
            GPUInfo(
                index=1,
                name="AMD Radeon AI PRO R9700",
                vendor="amd",
                total_vram_mb=32624,
                free_vram_mb=31700,
                hip_index=1,
                runtime_backend="Vulkan",
                runtime_device="Vulkan1",
            ),
        ]
    else:
        gpus = [
            GPUInfo(
                index=0,
                name="AMD Radeon AI PRO R9700",
                vendor="amd",
                total_vram_mb=32624,
                free_vram_mb=32400,
                hip_index=0,
                runtime_backend="ROCm",
                runtime_device="ROCm0",
            ),
            GPUInfo(
                index=1,
                name="AMD Radeon RX 9070 XT",
                vendor="amd",
                total_vram_mb=16304,
                free_vram_mb=16100,
                hip_index=1,
                runtime_backend="ROCm",
                runtime_device="ROCm1",
            ),
        ]
    return SystemInfo(
        os_name=os_name,
        cpu_name="Core Ultra 9 285K",
        cpu_cores_physical=24,
        cpu_cores_logical=24,
        total_ram_gb=47.4,
        free_ram_gb=free_ram_gb,
        gpus=gpus,
    )


def _deepseek_v41_model(tmp_path: Path) -> tuner.ModelEntry:
    lazy_bytes = int(125.889 * (1024**3))
    model = _fake_model_md(
        tmp_path,
        "DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS",
        279.84,
        {
            "general.architecture": "deepseek41",
            "deepseek41.block_count": 40,
            "deepseek41.context_length": 1048576,
            "deepseek41.embedding_length": 5120,
            "deepseek41.attention.head_count": 64,
            "deepseek41.attention.head_count_kv": 1,
            "deepseek41.attention.key_length": 512,
            "deepseek41.attention.value_length": 512,
            "deepseek41.attention.sliding_window": 128,
            "deepseek41.attention.kv_source_layers": [2, 8, 14, 20],
            "deepseek41.attention.compress_ratios": (
                [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0]
            ),
            "deepseek41.attention.indexer.key_length": 128,
            "deepseek41.attention.indexer.top_k": 512,
            "deepseek41.expert_count": 384,
            "deepseek41.expert_used_count": 6,
            "deepseek41.expert_feed_forward_length": 2304,
            "__read_lazy_tensor_bytes__": lazy_bytes,
            "__ple_tensor_dims__": [256, 768022850],
            "__ple_tensor_type__": 13,
        },
    )
    mmproj = tmp_path / "mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf"
    mmproj.write_bytes(b"GGUF" + b"\x00" * 1024)
    model.mmproj = mmproj
    return model


def _b13435_caps() -> tuner.RuntimeCapabilities:
    return tuner.parse_runtime_capabilities_from_help(
        "-m, --model FNAME          model path\n"
        "-c, --ctx-size N           context size\n"
        "-ctk, --cache-type-k TYPE  KV cache data type for K (allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1, f8_e4m3)\n"
        "-ctv, --cache-type-v TYPE  KV cache data type for V (allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1, f8_e4m3)\n"
        "--moe-cache-mib N          GPU cache size in MiB\n"
        "--moe-cache-cpu-share F    CPU share\n"
        "--moe-cache-fit            pick MoE cache arguments\n"
        "--spec-draft-n-ubatch N    draft ubatch\n"
        "-cdisk, --cache-disk PATH  persistent disk prompt cache\n",
        binary_path="b13435-llama-server",
        build_number=13435,
        commit="0c93da0d7",
    )


def test_b13435_flag_manifest_and_moe_cache_fit_capability() -> None:
    doc_new = json.loads(
        (ROOT / "docs" / "llama-b13435-server-flags.json").read_text(encoding="utf-8")
    )
    doc_old = json.loads(
        (ROOT / "docs" / "llama-b13414-server-flags.json").read_text(encoding="utf-8")
    )
    assert doc_new["tag"] == "b13435"
    assert doc_new["commit"] == "0c93da0d7"
    assert sorted(set(doc_new["flags"]) - set(doc_old["flags"])) == ["--moe-cache-fit"]
    assert set(doc_old["flags"]) - set(doc_new["flags"]) == set()

    caps = _b13435_caps()
    assert caps.supports_moe_cache_mib is True
    assert caps.supports_moe_cache_fit is True
    assert caps.supports_cache_disk is True

    caps_old = tuner.parse_runtime_capabilities_from_help(
        "-m, --model FNAME\n--moe-cache-mib N\n",
        build_number=13414,
    )
    assert caps_old.supports_moe_cache_mib is True
    assert caps_old.supports_moe_cache_fit is False

    # --moe-cache-fit must not be claimed when --moe-cache-mib itself is absent.
    caps_no_dev = tuner.parse_runtime_capabilities_from_help(
        "-m, --model FNAME\n--moe-cache-fit\n",
        build_number=13435,
    )
    assert caps_no_dev.supports_moe_cache_fit is False


def test_aion_profile_and_b13433_build_gate(tmp_path: Path, monkeypatch) -> None:
    profiles = load_profiles(SETTINGS_DIR)
    prof = match_profile("Aion-1.0-Instruct-2.3B-Q8_0", profiles, arch="aion")
    assert prof.source_file == "aion.yaml"
    assert prof.min_llama_build == 13433

    aion_model = _fake_model_md(
        tmp_path,
        "Aion-1.0-Instruct-2.3B-Q8_0",
        2.5,
        {
            "general.architecture": "aion",
            "aion.block_count": 28,
            "aion.context_length": 131072,
            "aion.embedding_length": 2048,
            "aion.attention.head_count": 16,
            "aion.attention.head_count_kv": 8,
            "aion.attention.key_length": 128,
            "aion.attention.value_length": 128,
            "aion.attention.sliding_window": 4096,
            "aion.attention.sliding_window_pattern": [
                (i % 4 != 3) for i in range(28)
            ],
        },
    )
    # 7 of 28 layers are full attention; 21 are SWA.
    assert scanner.metadata_attention_layer_count(aion_model.metadata) == 7

    dummy_bin = tmp_path / "llama-server"
    dummy_bin.write_bytes(b"llama-server")
    dummy_bin.chmod(0o755)
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _b: 13414)
    ok_old, msg_old, _ = tuner.check_model_build(aion_model, str(dummy_bin))
    assert not ok_old and "13433" in msg_old and "aion" in msg_old

    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _b: 13435)
    ok_new, msg_new, _ = tuner.check_model_build(aion_model, str(dummy_bin))
    assert ok_new, msg_new


def test_deepseek41_exact_csa2_hca_and_swa_kv_math(tmp_path: Path) -> None:
    model = _deepseek_v41_model(tmp_path)
    k_mb, v_mb = tuner.kv_per_token_parts_mb_from_metadata(model.metadata)
    assert v_mb == 0.0
    # (3/2 + 1/1 + 1.0 mirror) * 640 * 2 bytes = 4480 bytes/tok in F16
    assert k_mb == pytest.approx(4480.0 / (1024.0 * 1024.0), rel=1e-6)
    # At 131,072 tokens in q8_0 (conservative factor 0.55 -> 308.0 MiB vs live 297.5 MiB at 0.53125).
    q8_131k_mib = k_mb * tuner.kv_quant_factor("q8_0") * 131072
    assert q8_131k_mib == pytest.approx(308.0, abs=0.5)
    assert k_mb * (34.0 / 64.0) * 131072 == pytest.approx(297.50, abs=0.05)

    swa_gb = tuner.swa_kv_cache_gb_from_metadata(
        model.metadata, cache_k="q8_0", cache_v="q8_0", n_parallel=1, ubatch=4096
    )
    assert 0.10 < swa_gb < 0.20


def test_deepseek41_auto_dio_moe_streaming_hip_1m_and_vulkan_2gb_guard(
    tmp_path: Path, monkeypatch
) -> None:
    model = _deepseek_v41_model(tmp_path)
    prof = match_profile(model.name, load_profiles(SETTINGS_DIR), arch=model.architecture)
    caps = _b13435_caps()
    nvme = StorageInfo(tier="nvme", mount_point="C:\\", free_gb=500.0, total_gb=4000.0)

    # 1. HIP Auto default: 131k Q8_0, all 40 MoE layers on host, large GPU MoE cache, -ub 4096.
    sys_hip = _dual_rdna4_system(os_name="Windows", backend="ROCm", free_ram_gb=30.0)
    cfg_hip = tuner.compute_config(
        model,
        sys_hip,
        prof,
        runtime_capabilities=caps,
        storage_info=nvme,
    )
    assert cfg_hip.ctx == 131072
    assert cfg_hip.cache_k == "q8_0" and cfg_hip.cache_v == "q8_0"
    assert cfg_hip.n_cpu_moe == 40
    assert cfg_hip.moe_cache_auto is True
    assert cfg_hip.moe_cache_mib >= 18000
    assert cfg_hip.ubatch == 4096
    assert cfg_hip.estimated_kv_gb < 0.5
    assert "Direct-I/O MoE streaming" in (cfg_hip.warning or "")

    # 2. HIP Manual 1M context: ubatch automatically steps down to 512 to bound ctx * ubatch.
    cfg_1m = tuner.compute_config(
        model,
        sys_hip,
        prof,
        user_ctx=1048576,
        runtime_capabilities=caps,
        storage_info=nvme,
    )
    assert cfg_1m.ctx == 1048576
    assert cfg_1m.cache_k == "q8_0" and cfg_1m.cache_v == "q8_0"
    assert cfg_1m.n_cpu_moe == 40
    assert cfg_1m.ubatch == 512
    assert cfg_1m.moe_cache_mib >= 16000
    assert 2.2 < cfg_1m.estimated_kv_gb < 2.7

    # 3. Windows AMD Vulkan: ubatch <= 2048, multi-GPU spread preserved, per-GPU <= 11.5 GiB cap.
    monkeypatch.setattr(tuner.platform, "system", lambda: "Windows")
    sys_vk = _dual_rdna4_system(os_name="Windows", backend="Vulkan", free_ram_gb=30.0)
    cfg_vk = tuner.compute_config(
        model,
        sys_vk,
        prof,
        runtime_capabilities=caps,
        storage_info=nvme,
    )
    assert cfg_vk.ctx == 131072
    assert cfg_vk.cache_k == "q8_0" and cfg_vk.cache_v == "q8_0"
    assert cfg_vk.n_cpu_moe == 40
    assert cfg_vk.ubatch <= 2048
    assert cfg_vk.tensor_split is not None and "," in cfg_vk.tensor_split
    assert 12000 <= cfg_vk.moe_cache_mib <= 19000
    assert "2 GiB" in (cfg_vk.runtime_capabilities_note or "")


def test_dspark_emits_small_draft_ubatch_64(tmp_path: Path, monkeypatch) -> None:
    assert "dspark" in tuner._SMALL_DRAFT_UBATCH_TYPES
    monkeypatch.setattr(
        tuner,
        "_probe_supported_flags",
        lambda _b: frozenset({"--spec-type", "--spec-draft-n-ubatch"}),
    )
    model = _deepseek_v41_model(tmp_path)
    draft_path = tmp_path / "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
    draft_path.write_bytes(b"GGUF" + b"\x00" * 1024)
    draft = tuner.ModelEntry(
        path=draft_path,
        name=draft_path.stem,
        group="DeepSeek",
        size_bytes=int(7.43 * (1024**3)),
        metadata={
            "general.architecture": "dflash",
            "dflash.block_count": 3,
            "dflash.embedding_length": 5120,
            "dflash.block_size": 5,
            "dflash.target_layers": [37, 38, 39],
            "dflash.has_confidence_head": True,
            "dflash.sample_from_anchor": True,
        },
    )
    prof = match_profile(model.name, load_profiles(SETTINGS_DIR), arch=model.architecture)
    sys_hip = _dual_rdna4_system(os_name="Windows", backend="ROCm", free_ram_gb=30.0)
    caps = _b13435_caps()
    nvme = StorageInfo(tier="nvme", mount_point="C:\\", free_gb=500.0, total_gb=4000.0)
    cfg = tuner.compute_config(
        model,
        sys_hip,
        prof,
        draft_model=draft,
        runtime_capabilities=caps,
        storage_info=nvme,
    )
    cmd = tuner.build_command(
        model,
        cfg,
        prof,
        draft_model=draft,
        server_binary="llama-server",
        enable_speculative=True,
    )
    assert "--spec-draft-n-ubatch" in cmd
    ub_idx = cmd.index("--spec-draft-n-ubatch")
    assert cmd[ub_idx + 1] == "64"


def _write_minimal_gguf(
    path: Path,
    *,
    kvs: dict[str, tuple[int, bytes]],
    tensors: list[tuple[str, list[int], int]],
) -> None:
    def _wstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, (vtype, raw) in kvs.items():
        out += _wstr(k)
        out += struct.pack("<I", vtype)
        out += raw
    for name, dims, ttype in tensors:
        out += _wstr(name)
        out += struct.pack("<I", len(dims))
        for d in dims:
            out += struct.pack("<Q", d)
        out += struct.pack("<IQ", ttype, 0)
    path.write_bytes(bytes(out))


def test_scanner_merges_ggml_types_from_split_shards_when_shard1_has_zero_tensors(
    tmp_path: Path,
) -> None:
    p1 = tmp_path / "DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00002.gguf"
    p2 = tmp_path / "DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00002-of-00002.gguf"

    def _sval(s: str) -> tuple[int, bytes]:
        b = s.encode("utf-8")
        return (8, struct.pack("<Q", len(b)) + b)

    _write_minimal_gguf(
        p1,
        kvs={
            "general.architecture": _sval("deepseek41"),
            "deepseek41.block_count": (4, struct.pack("<I", 40)),
            "deepseek41.context_length": (4, struct.pack("<I", 1048576)),
            "split.count": (4, struct.pack("<I", 2)),
            "split.no": (4, struct.pack("<I", 0)),
        },
        tensors=[],
    )
    _write_minimal_gguf(
        p2,
        kvs={
            "split.count": (4, struct.pack("<I", 2)),
            "split.no": (4, struct.pack("<I", 1)),
        },
        tensors=[
            ("blk.39.ffn_gate_exps.weight", [5120, 2304, 384], 16),
            ("per_layer_token_embd.weight", [256, 1024], 13),
        ],
    )
    models = scanner.scan_models(tmp_path)
    assert len(models) == 1
    md = models[0].metadata
    assert 16 in (md.get("__ggml_types__") or [])
    assert 13 in (md.get("__ggml_types__") or [])
    assert md.get("__max_block_index__") == 39
