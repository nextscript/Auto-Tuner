"""Regression tests for llama.cpp b13710 audit, GLM-5.4 / Dory 2.0 profiles,
multi-shard MoE spans, generalized --no-mmproj-offload, and Windows RAM utilization."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Dict, List, Tuple

import scanner
import tuner
from performance_target import resolve_performance_target
from settings_loader import load_profiles, match_profile
from test_llama_b13435 import _dual_rdna4_system
from test_smoke import _fake_model_md

ROOT = Path(__file__).resolve().parent.parent
SETTINGS_DIR = ROOT / "settings"


def _write_synthetic_gguf_shard(
    path: Path,
    kv: Dict[str, object],
    tensors: List[Tuple[str, int, int]],
) -> None:
    """Write a minimal valid GGUF v3 file with exact tensor sizes (no real weights).

    *tensors* is a list of ``(name, ggml_type, n_bytes)``.
    """

    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def pack_kv(key: str, val: object) -> bytes:
        out = pack_str(key)
        if isinstance(val, bool):
            return out + struct.pack("<I?", 7, val)
        if isinstance(val, int):
            return out + struct.pack("<II", 4, val)
        if isinstance(val, float):
            return out + struct.pack("<If", 6, val)
        if isinstance(val, str):
            return out + struct.pack("<I", 8) + pack_str(val)
        raise TypeError(f"Unsupported synthetic KV type: {type(val)}")

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, v in kv.items():
        buf += pack_kv(k, v)

    offset = 0
    for name, ggml_type, n_bytes in tensors:
        buf += pack_str(name)
        buf += struct.pack("<I", 1)  # n_dims = 1
        buf += struct.pack("<Q", max(1, n_bytes))
        buf += struct.pack("<I", ggml_type)
        buf += struct.pack("<Q", offset)
        # Align next tensor to 32 bytes
        offset += ((n_bytes + 31) // 32) * 32

    align = 32
    pad = (align - (len(buf) % align)) % align
    buf += b"\x00" * pad
    buf += b"\x00" * offset
    path.write_bytes(bytes(buf))


def test_b13710_flag_manifest_and_prompt_hints_capability() -> None:
    doc_new = json.loads(
        (ROOT / "docs" / "llama-b13710-server-flags.json").read_text(encoding="utf-8")
    )
    doc_old = json.loads(
        (ROOT / "docs" / "llama-b13604-server-flags.json").read_text(encoding="utf-8")
    )

    assert doc_new["tag"] == "b13710"
    assert doc_new["commit"] == "5090ef288"
    assert len(doc_new["flags"]) == 437
    assert sorted(set(doc_new["flags"]) - set(doc_old["flags"])) == ["--prompt-hints"]
    assert sorted(set(doc_old["flags"]) - set(doc_new["flags"])) == []
    assert (
        doc_new["binaries"]["vulkan"]["help_sha256"]
        == doc_new["binaries"]["hip"]["help_sha256"]
    )
    assert "--prompt-hints" in tuner._ARG_FLAGS_WITH_VALUES

    caps = tuner.parse_runtime_capabilities_from_help(
        "usage: llama-server\n  -m, --model FNAME\n  --prompt-hints [on|off]\n",
        build_number=13710,
    )
    assert caps.probed is True
    assert caps.supports_prompt_hints is True

    caps_old = tuner.parse_runtime_capabilities_from_help(
        "usage: llama-server\n  -m, --model FNAME\n",
        build_number=13604,
    )
    assert caps_old.supports_prompt_hints is False


def test_b13710_blocker_verified_build_ceilings() -> None:
    assert tuner._QWEN4EXP_MTP_HEAD_VERIFIED_BUILD >= 13710
    assert tuner._QWEN4_HIP_DISABLE_GRAPHS_VERIFIED_BUILD >= 13710
    assert tuner._DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD >= 13710


def test_glm54_profile_kv_swa_indexer_and_nonshiftable(tmp_path: Path) -> None:
    profiles = load_profiles(SETTINGS_DIR)
    prof = match_profile("GLM-5.4-GSQ-RCO-IQ1_M", profiles, arch="glm-loop")
    assert prof.source_file == "glm-5_4.yaml"
    assert prof.min_llama_build == 13688
    assert prof.auto_draft is False
    assert tuner._ARCH_MIN_BUILD["glm-loop"] == (13688, "PR #35707")
    assert "glm-loop" in tuner._KNOWN_MOE_ARCHS
    assert "glm-loop" in tuner._NON_SHIFTABLE_CACHE_ARCHS

    # Also authoritative by architecture even on an opaque filename
    assert match_profile("opaque-loop.gguf", profiles, arch="glm-loop").source_file == "glm-5_4.yaml"

    idx_types = [i < 21 for i in range(78)]
    md = {
        "general.architecture": "glm-loop",
        "glm-loop.block_count": 78,
        "glm-loop.context_length": 1048576,
        "glm-loop.embedding_length": 6144,
        "glm-loop.attention.head_count": 64,
        "glm-loop.attention.head_count_kv": 1,
        "glm-loop.attention.key_length": 576,
        "glm-loop.attention.value_length": 512,
        "glm-loop.attention.key_length_mla": 256,
        "glm-loop.attention.value_length_mla": 256,
        "glm-loop.attention.kv_lora_rank": 512,
        "glm-loop.attention.indexer.key_length": 128,
        "glm-loop.attention.indexer.types": idx_types,
        "glm-loop.attention.sliding_window": 128,
        "glm-loop.loop.start": 26,
        "glm-loop.loop.end": 54,
        "glm-loop.loop.count": 2,
        "glm-loop.expert_count": 256,
    }
    assert scanner.metadata_attention_layer_count(md) == 78

    # K-only MLA (78*576*2) + 21 full DSA indexer layers (21*128*2), V=0
    k_mb, v_mb = tuner.kv_per_token_parts_mb_from_metadata(md)
    expected_k_mb = (78 * 576 * 2 + 21 * 128 * 2) / (1024.0 * 1024.0)
    assert abs(k_mb - expected_k_mb) < 1e-6
    assert v_mb == 0.0

    # 28 looped SWA-128 MLA slots (K-only)
    swa_gb = tuner.swa_kv_cache_gb_from_metadata(md, cache_k="f16", cache_v="f16", n_parallel=1, ubatch=512)
    expected_cells = ((128 + 512 + 255) // 256) * 256  # 768
    expected_swa_gb = (28 * 1 * 576 * 2 * expected_cells) / (1024.0**3)
    assert abs(swa_gb - expected_swa_gb) < 1e-6

    model = _fake_model_md(tmp_path, "GLM-5.4-GSQ-RCO-IQ1_M", 172.3, md)
    sys_info = _dual_rdna4_system(backend="Vulkan")
    cfg = tuner.compute_config(model, sys_info, prof)
    assert tuner._model_supports_cache_reuse(model, cfg, prof) is False


def test_dory2_profile_attention_and_gdp_recurrent_slots() -> None:
    profiles = load_profiles(SETTINGS_DIR)
    prof = match_profile("NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16", profiles, arch="dory2")
    assert prof.source_file == "dory-2.yaml"
    assert prof.required_runtime_markers == ["dory2"]
    assert match_profile("opaque.gguf", profiles, arch="dory2").source_file == "dory-2.yaml"

    pat = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-"
    assert len(pat) == 52
    md = {
        "general.architecture": "dory2",
        "dory2.block_count": 52,
        "dory2.context_length": 262144,
        "dory2.embedding_length": 3072,
        "dory2.attention.head_count": 24,
        "dory2.attention.head_count_kv": 8,
        "dory2.attention.key_length": 128,
        "dory2.attention.value_length": 128,
        "dory2.input_layer_count": 14,
        "dory2.recurrent_layer_count": 24,
        "dory2.output_layer_count": 14,
        "dory2.num_loops": 4,
        "dory2.recurrent_kv_cache_mode": "per_loop",
        "dory2.layer_pattern": pat,
        "dory2.ssm.conv_kernel": 4,
        "dory2.ssm.group_count": 8,
        "dory2.ssm.householder_count": 3,
        "dory2.ssm.inner_size": 3072,
        "dory2.ssm.state_size": 64,
    }
    assert scanner.metadata_is_hybrid_architecture(md) is True
    # 2 input '*' + 3 recurrent '*' * 4 loops + 1 output '*' = 15
    assert scanner.metadata_attention_layer_count(md) == 15

    # 6 input 'M' + 11 recurrent 'M' * 4 loops + 6 output 'M' = 56 GDP slots
    rec_gb = tuner.recurrent_state_gb_from_metadata(md, n_parallel=1, snapshot_count=0)
    v_dim = 3072 // 8
    channels = 8 * (64 + 3 * (64 + v_dim))
    elems = (4 - 1) * channels + 64 * 64 * 8
    expected_gb = (56 * elems * 4) / (1024.0**3)
    assert abs(rec_gb - expected_gb) < 1e-6


def test_short_stem_draft_pairing_glm54_and_minor_version_rejection(tmp_path: Path) -> None:
    target = tmp_path / "GLM-5.4-GSQ-RCO-IQ1_M-00001-of-00005.gguf"
    draft_54 = tmp_path / "mtp-GLM-5.4-Q8_0.gguf"
    draft_50 = tmp_path / "mtp-GLM-5-Q8_0.gguf"
    draft_53 = tmp_path / "mtp-GLM-5.3-Q8_0.gguf"
    for p in (target, draft_54, draft_50, draft_53):
        p.write_bytes(b"GGUF")

    pairing = tmp_path / "GLM-5.4-GSQ-RCO-IQ1_M.gguf"
    assert scanner.is_draft_compatible(pairing, draft_54) is True
    assert scanner.is_draft_compatible(pairing, draft_50) is False
    assert scanner.is_draft_compatible(pairing, draft_53) is False
    assert scanner._find_draft(pairing, [draft_50, draft_53, draft_54]) == draft_54


def test_multishard_gguf_merges_exact_moe_expert_and_block_spans(tmp_path: Path) -> None:
    s1 = tmp_path / "HugeMoE-Q2_K-00001-of-00002.gguf"
    s2 = tmp_path / "HugeMoE-Q2_K-00002-of-00002.gguf"
    _write_synthetic_gguf_shard(
        s1,
        kv={
            "general.architecture": "glm-loop",
            "glm-loop.block_count": 4,
            "glm-loop.expert_count": 256,
            "split.count": 2,
            "split.no": 0,
        },
        tensors=[
            ("token_embd.weight", 8, 4096),
            ("blk.0.attn_q.weight", 8, 2048),
            ("blk.0.ffn_gate.weight", 8, 2048),  # dense leading layer
            ("blk.1.attn_q.weight", 8, 1024),
            ("blk.1.ffn_gate_exps.weight", 10, 16384),
        ],
    )
    _write_synthetic_gguf_shard(
        s2,
        kv={
            "split.count": 2,
            "split.no": 1,
        },
        tensors=[
            ("blk.2.attn_q.weight", 8, 1024),
            ("blk.2.ffn_up_exps.weight", 10, 16384),
            ("blk.3.attn_q.weight", 8, 1024),
            ("blk.3.ffn_down_exps.weight", 10, 16384),
            ("output.weight", 8, 4096),
        ],
    )

    entries = scanner.scan_models(tmp_path)
    assert len(entries) == 1
    md = entries[0].metadata
    assert md["__moe_expert_bytes_by_layer__"] == [0, 16384, 16384, 16384]
    assert md["__block_bytes_by_layer__"] == [4096, 17408, 17408, 17408]
    assert md["__input_embedding_bytes__"] == 4096
    assert md["__tied_output_embedding__"] is False
    assert md["__ggml_types__"] == [8, 10]

    # Exact per-layer weights put dense layer 0 and output-carrying layer 3 accurately
    slots = tuner._compute_slot_layer_gpu_bytes(
        md=md,
        n_phys=4,
        placement_model_size_gb=entries[0].size_gb,
        is_moe_cfg=True,
        n_cpu_moe=4,
        estimated_kv_gb=0.0,
        no_kv_offload=False,
        recurrent_state_vram_gb=0.0,
    )
    assert len(slots) == 4
    assert slots[0] > slots[1]  # dense leading block heavier than MoE shared block
    assert slots[3] > slots[1]  # trailing block includes output.weight


def test_auto_mmproj_offload_direct_io_spilled_moe_dense_and_override(
    tmp_path: Path, monkeypatch
) -> None:
    profiles = load_profiles(SETTINGS_DIR)
    sys_hip = _dual_rdna4_system(backend="ROCm")
    sys_vk = _dual_rdna4_system(backend="Vulkan")

    caps_b13710 = tuner.RuntimeCapabilities(
        probed=True,
        binary_path="llama-server.exe",
        build_number=13710,
        supports_moe_cache_mib=True,
        supports_moe_cache_fit=True,
        supports_prompt_hints=True,
        supported_flags=frozenset({"--moe-cache-mib", "--spec-type", "--no-mmproj-offload"}),
    )
    monkeypatch.setattr(tuner, "probe_runtime_capabilities", lambda _b: caps_b13710)

    # Create a real-sized (~1.2 GiB sparse/reported) mmproj via monkeypatched stat
    mm_big = tmp_path / "mmproj-Big-BF16.gguf"
    mm_big.write_bytes(b"GGUF")
    mm_tiny = tmp_path / "mmproj-Tiny-Stub.gguf"
    mm_tiny.write_bytes(b"GGUF" * 257)  # 1028 bytes synthetic stub

    real_stat = Path.stat

    def fake_stat(self: Path, *args, **kwargs):
        st = real_stat(self, *args, **kwargs)
        if self == mm_big:
            class _FakeStat:
                st_size = int(3.1 * 1024**3)
                st_mtime_ns = st.st_mtime_ns
                st_mode = st.st_mode
            return _FakeStat()
        return st

    monkeypatch.setattr(Path, "stat", fake_stat)

    # 1. Spilled MoE (non-qwen4exp, e.g. NemoChonk-Nano-95B 38.6G + 3.1G mmproj)
    nano_md = {
        "general.architecture": "nemochonk",
        "nemochonk.block_count": 40,
        "nemochonk.context_length": 1048576,
        "nemochonk.embedding_length": 4096,
        "nemochonk.attention.head_count": 32,
        "nemochonk.attention.head_count_kv": [1 if i % 5 == 3 else 0 for i in range(40)],
        "nemochonk.attention.key_length": 256,
        "nemochonk.attention.value_length": 256,
        "nemochonk.expert_count": 512,
    }
    nano = _fake_model_md(tmp_path, "NemoChonk-Nano-95B-IQ3_XXS", 38.6, nano_md)
    nano.mmproj = mm_big
    draft_nano = _fake_model_md(tmp_path, "mtp-NemoChonk-Nano-95B-Q8_0", 3.3, {"general.architecture": "nemochonk"})
    prof_nano = match_profile(nano.name, profiles, arch="nemochonk")
    cfg_nano = tuner.compute_config(
        nano,
        sys_hip,
        prof_nano,
        draft_model=draft_nano,
        perf_target=resolve_performance_target("throughput"),
        runtime_binary="llama-server.exe",
    )
    assert cfg_nano.no_mmproj_offload is True
    assert cfg_nano.full_offload is True
    assert cfg_nano.n_cpu_moe is None
    cmd_nano = tuner.build_command(nano, cfg_nano, prof_nano, draft_model=draft_nano)
    assert "--no-mmproj-offload" in cmd_nano

    # Explicit --mmproj-offload in extra_args overrides auto --no-mmproj-offload
    cmd_override = tuner.build_command(
        nano, cfg_nano, prof_nano, draft_model=draft_nano, extra_args=["--mmproj-offload"]
    )
    assert "--no-mmproj-offload" not in cmd_override
    assert "--mmproj-offload" in cmd_override

    # 2. Direct-I/O Huge-MoE (GLM-5.4 172 GiB) -> auto-offloads mmproj + HIP RAM pinning
    glm_md = {
        "general.architecture": "glm-loop",
        "glm-loop.block_count": 78,
        "glm-loop.context_length": 1048576,
        "glm-loop.embedding_length": 6144,
        "glm-loop.attention.head_count": 64,
        "glm-loop.attention.head_count_kv": 1,
        "glm-loop.attention.key_length": 576,
        "glm-loop.attention.value_length": 512,
        "glm-loop.attention.key_length_mla": 256,
        "glm-loop.attention.value_length_mla": 256,
        "glm-loop.attention.kv_lora_rank": 512,
        "glm-loop.attention.indexer.key_length": 128,
        "glm-loop.attention.indexer.types": [i < 21 for i in range(78)],
        "glm-loop.attention.sliding_window": 128,
        "glm-loop.loop.start": 26,
        "glm-loop.loop.end": 54,
        "glm-loop.loop.count": 2,
        "glm-loop.expert_count": 256,
        "__moe_expert_bytes_by_layer__": [0, 0, 0] + [int(2.086 * 1024**3)] * 75,
    }
    glm = _fake_model_md(tmp_path, "GLM-5.4-GSQ-RCO-IQ1_M", 172.3, glm_md)
    glm.mmproj = mm_big
    prof_glm = match_profile(glm.name, profiles, arch="glm-loop")
    cfg_glm_hip = tuner.compute_config(
        glm, sys_hip, prof_glm, perf_target=resolve_performance_target("throughput"), runtime_binary="llama-server.exe"
    )
    assert cfg_glm_hip.no_mmproj_offload is True
    assert cfg_glm_hip.moe_cache_mib >= 10000
    assert cfg_glm_hip.env_overrides.get("GGML_CUDA_REGISTER_HOST") == "1"

    cfg_glm_vk = tuner.compute_config(
        glm, sys_vk, prof_glm, perf_target=resolve_performance_target("throughput"), runtime_binary="llama-server.exe"
    )
    assert cfg_glm_vk.no_mmproj_offload is True
    assert cfg_glm_vk.ubatch <= 1024
    assert "GGML_CUDA_REGISTER_HOST" not in cfg_glm_vk.env_overrides

    # 3. Synthetic 1 KB mmproj stub (<100 MiB) must NOT flip existing tests to --no-mmproj-offload
    glm_stub = _fake_model_md(tmp_path, "GLM-5.4-GSQ-RCO-IQ1_M", 172.3, glm_md)
    glm_stub.mmproj = mm_tiny
    cfg_stub = tuner.compute_config(
        glm_stub, sys_hip, prof_glm, perf_target=resolve_performance_target("throughput"), runtime_binary="llama-server.exe"
    )
    assert cfg_stub.no_mmproj_offload is False


def test_windows_vulkan_partial_moe_uses_load_mode_none_but_hip_stays_auto(
    tmp_path: Path,
) -> None:
    profiles = load_profiles(SETTINGS_DIR)
    md = {
        "general.architecture": "llama4",
        "llama4.block_count": 48,
        "llama4.context_length": 131072,
        "llama4.embedding_length": 5120,
        "llama4.attention.head_count": 40,
        "llama4.attention.head_count_kv": 8,
        "llama4.expert_count": 16,
    }
    scout = _fake_model_md(tmp_path, "Llama-4-Scout-17B-16E-Instruct-UD-Q4_K_XL", 57.7, md)
    prof = match_profile(scout.name, profiles, arch="llama4")
    pt = resolve_performance_target(prof.performance_target or "balanced")

    cfg_vk = tuner.compute_config(scout, _dual_rdna4_system(backend="Vulkan"), prof, perf_target=pt)
    assert cfg_vk.n_cpu_moe is not None and cfg_vk.n_cpu_moe > 0
    assert cfg_vk.load_mode == "none"

    cfg_hip = tuner.compute_config(scout, _dual_rdna4_system(backend="ROCm"), prof, perf_target=pt)
    assert cfg_hip.n_cpu_moe is not None and cfg_hip.n_cpu_moe > 0
    assert cfg_hip.load_mode == "auto"


def test_vulkan_direct_io_disables_huge_draft_when_cache_starved(
    tmp_path: Path, monkeypatch
) -> None:
    profiles = load_profiles(SETTINGS_DIR)
    sys_vk = _dual_rdna4_system(os_name="Windows", backend="Vulkan")
    caps_b13710 = tuner.RuntimeCapabilities(
        probed=True,
        binary_path="llama-server.exe",
        build_number=13710,
        supports_moe_cache_mib=True,
        supports_moe_cache_fit=True,
        supported_flags=frozenset({"--moe-cache-mib", "--spec-type"}),
    )
    monkeypatch.setattr(tuner, "probe_runtime_capabilities", lambda _b: caps_b13710)

    # 179G MoE with 16.5G shared weights + huge 14G external draft -> <4 GiB VK cache left
    md = {
        "general.architecture": "nemochonk",
        "nemochonk.block_count": 52,
        "nemochonk.context_length": 1048576,
        "nemochonk.embedding_length": 5632,
        "nemochonk.attention.head_count": 32,
        "nemochonk.attention.head_count_kv": [1 if i % 4 == 3 else 0 for i in range(52)],
        "nemochonk.attention.key_length": 256,
        "nemochonk.attention.value_length": 256,
        "nemochonk.expert_count": 512,
        "__moe_expert_bytes_by_layer__": [0, 0] + [int(3.38 * 1024**3)] * 48 + [0, 0],
    }
    big = _fake_model_md(tmp_path, "NemoChonk-Flash-422B-Q2_K", 178.9, md)
    huge_draft = _fake_model_md(tmp_path, "mtp-NemoChonk-Flash-422B-BF16", 14.0, {"general.architecture": "nemochonk"})
    prof = match_profile(big.name, profiles, arch="nemochonk")
    cfg = tuner.compute_config(
        big, sys_vk, prof, draft_model=huge_draft, perf_target=resolve_performance_target("throughput"), runtime_binary="llama-server.exe"
    )
    assert cfg.memory_disable_draft is True
    assert cfg.draft_vram_gb == 0.0
    assert cfg.moe_cache_mib >= 4096
    cmd = tuner.build_command(big, cfg, prof, draft_model=huge_draft)
    assert "-md" not in cmd


def test_sequential_primary_first_gpu_waterfall_fills_32gb_before_16gb(
    tmp_path: Path,
) -> None:
    """Models >30 GB and <44 GB must fill the 32 GB primary GPU to its usable
    cap FIRST and spill only the remainder onto the 16 GB secondary GPU."""
    profiles = load_profiles(SETTINGS_DIR)
    sys_vk = _dual_rdna4_system(backend="Vulkan")
    # Vulkan order: Vulkan0 = 16 GB RX 9070 XT, Vulkan1 = 32 GB R9700.
    r9700 = next(g for g in sys_vk.gpus if g.total_vram_mb > 20000)
    r9700_cap = tuner._gpu_usable_cap_gb(r9700, True)
    assert r9700_cap >= 29.0

    # 1. Dense 35 GB model: R9700 receives ~30 GB (~84%), 9070 XT receives only ~5-6 GB (~16%).
    dense_md = {
        "general.architecture": "llama",
        "llama.block_count": 64,
        "llama.context_length": 32768,
        "llama.embedding_length": 8192,
        "llama.attention.head_count": 64,
        "llama.attention.head_count_kv": 8,
    }
    dense = _fake_model_md(tmp_path, "TestDense-70B-Q4_K_M", 35.0, dense_md)
    cfg_d = tuner.compute_config(
        dense, sys_vk, match_profile(dense.name, profiles), user_ctx=8192
    )
    assert cfg_d.tensor_split is not None
    small_frac, large_frac = [float(x) for x in cfg_d.tensor_split.split(",")]
    # Waterfall fills 32 GB primary (~80%+) instead of 2:1 proportional (~67%).
    assert large_frac > 0.75
    assert small_frac < 0.25

    # 2. Full-GPU MoE 36 GB model: 32 GB R9700 receives >= 75% of layers first,
    # leaving most of the 16 GB RX 9070 XT free.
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
    moe = _fake_model_md(tmp_path, "TestMoE-74B-Q3_K_XL", 36.0, moe_md)
    cfg_m = tuner.compute_config(
        moe, sys_vk, match_profile(moe.name, profiles, arch="qwen3moe"), user_ctx=16384
    )
    assert cfg_m.full_offload is True
    assert cfg_m.tensor_split is not None
    small_l, large_l = [int(round(float(x))) for x in cfg_m.tensor_split.split(",")]
    assert small_l + large_l == 48
    assert large_l >= 36  # >= 75% on 32 GB R9700, <= 12 layers on 16 GB RX 9070 XT
    assert small_l <= 12


def test_direct_io_emits_moe_cache_fit_and_no_repack_on_probed_b13710(
    tmp_path: Path, monkeypatch
) -> None:
    profiles = load_profiles(SETTINGS_DIR)
    sys_hip = _dual_rdna4_system(backend="ROCm")
    sys_vk = _dual_rdna4_system(backend="Vulkan")

    caps_b13710 = tuner.RuntimeCapabilities(
        probed=True,
        binary_path="llama-server.exe",
        build_number=13710,
        supports_moe_cache_mib=True,
        supports_moe_cache_fit=True,
        supports_prompt_hints=True,
        supported_flags=frozenset(
            {"--moe-cache-mib", "--moe-cache-fit", "--no-repack", "--spec-type"}
        ),
    )
    monkeypatch.setattr(tuner, "probe_runtime_capabilities", lambda _b: caps_b13710)

    # GLM-5.4 on HIP: uses --moe-cache-fit + --no-repack and omits --tensor-split
    glm_md = {
        "general.architecture": "glm-loop",
        "glm-loop.block_count": 78,
        "glm-loop.context_length": 1048576,
        "glm-loop.embedding_length": 6144,
        "glm-loop.attention.head_count": 64,
        "glm-loop.attention.head_count_kv": 1,
        "glm-loop.attention.key_length": 576,
        "glm-loop.attention.value_length": 512,
        "glm-loop.attention.key_length_mla": 256,
        "glm-loop.attention.value_length_mla": 256,
        "glm-loop.attention.kv_lora_rank": 512,
        "glm-loop.attention.indexer.key_length": 128,
        "glm-loop.attention.indexer.types": [i < 21 for i in range(78)],
        "glm-loop.attention.sliding_window": 128,
        "glm-loop.loop.start": 26,
        "glm-loop.loop.end": 54,
        "glm-loop.loop.count": 2,
        "glm-loop.expert_count": 256,
        "__moe_expert_bytes_by_layer__": [0, 0, 0] + [int(2.086 * 1024**3)] * 75,
    }
    glm = _fake_model_md(tmp_path, "GLM-5.4-GSQ-RCO-IQ1_M", 172.3, glm_md)
    prof_glm = match_profile(glm.name, profiles, arch="glm-loop")
    cfg_hip = tuner.compute_config(
        glm, sys_hip, prof_glm, perf_target=resolve_performance_target("throughput"), runtime_binary="llama-server.exe"
    )
    assert cfg_hip.moe_cache_fit is True
    cmd_hip = tuner.build_command(glm, cfg_hip, prof_glm, server_binary="llama-server.exe")
    assert "--moe-cache-fit" in cmd_hip
    assert "--moe-cache-mib" not in cmd_hip
    assert "--tensor-split" not in cmd_hip
    assert "--no-repack" in cmd_hip

    # NemoChonk-Flash-422B (latent 2-bank MoE) on Windows AMD Vulkan:
    # caps Vulkan --moe-cache-mib at <= 4352 MiB, keeps static trailing MoE
    # layers in R9700 VRAM (ncmoe < 52), and emits --no-repack.
    monkeypatch.setattr(tuner.platform, "system", lambda: "Windows")
    nc_md = {
        "general.architecture": "nemochonk",
        "nemochonk.block_count": 52,
        "nemochonk.context_length": 1048576,
        "nemochonk.embedding_length": 5632,
        "nemochonk.attention.head_count": 32,
        "nemochonk.attention.head_count_kv": [1 if i % 4 == 3 else 0 for i in range(52)],
        "nemochonk.attention.key_length": 256,
        "nemochonk.attention.value_length": 256,
        "nemochonk.expert_count": 512,
        "nemochonk.moe_latent_size": 1536,
        "__moe_expert_bytes_by_layer__": [0, 0] + [int(3.38 * 1024**3)] * 48 + [0, 0],
    }
    nc = _fake_model_md(tmp_path, "NemoChonk-Flash-422B-A24B-Preview-Q2_K", 178.9, nc_md)
    prof_nc = match_profile(nc.name, profiles, arch="nemochonk")
    cfg_nc_vk = tuner.compute_config(
        nc, sys_vk, prof_nc, perf_target=resolve_performance_target("throughput"), runtime_binary="llama-server.exe"
    )
    assert cfg_nc_vk.moe_cache_fit is False
    assert 2048 <= cfg_nc_vk.moe_cache_mib <= 4352
    assert cfg_nc_vk.n_cpu_moe is not None and cfg_nc_vk.n_cpu_moe < 50
    cmd_nc_vk = tuner.build_command(nc, cfg_nc_vk, prof_nc, server_binary="llama-server.exe")
    assert "--moe-cache-mib" in cmd_nc_vk
    assert "--no-repack" in cmd_nc_vk

