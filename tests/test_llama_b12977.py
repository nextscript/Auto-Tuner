"""v1.1.1 / b12977 audit: CLI flag parity with b12942 across fresh Windows
Vulkan & HIP stable (1.1.1) and prerelease (b12977) builds, official Alibaba
Qwen4 profile (b12969+, PR #33626, shared qwen4exp loader, 1M context),
qwen4 pre-tokenizer and dense qwen4exp (n_expert=0) build floors and MoE
classification, generic precision-only mmproj metadata pairing (e.g.
unrenamed Unsloth mmproj-F32.gguf), and re-verified blocker bounds."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import scanner
import tuner
from settings_loader import load_profiles, match_profile
from test_smoke import _fake_model_md

ROOT = Path(__file__).resolve().parent.parent


def _profiles():
    return load_profiles(ROOT / "settings")


def _manifest(tag: str) -> dict:
    return json.loads(
        (ROOT / f"docs/llama-{tag}-server-flags.json").read_text(encoding="utf-8")
    )


def _write_gguf_with_name(path: Path, general_name: str, arch: str = "clip") -> None:
    """Write a minimal valid GGUF v3 header containing general.architecture and general.name."""
    kvs = [
        ("general.architecture", arch),
        ("general.name", general_name),
    ]
    buf = bytearray()
    buf += struct.pack("<4sIQQ", b"GGUF", 3, 0, len(kvs))
    for k, v in kvs:
        kb = k.encode("utf-8")
        vb = v.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        buf += struct.pack("<I", 8)  # GGUF_TYPE_STRING
        buf += struct.pack("<Q", len(vb)) + vb
    path.write_bytes(bytes(buf))


# ------------------------------------------------------------------ manifest


def test_b12977_v111_manifest_matches_b12942_and_covers_all_profile_flags() -> None:
    current = _manifest("b12977")
    previous = _manifest("b12942")
    assert current["tag"] == "b12977"
    assert current["stable_tag"] == "v1.1.1"
    assert current["commit"] == "1579b0254"
    assert set(current["flags"]) == set(previous["flags"])
    assert len(current["flags"]) == 430
    assert len([f for f in current["flags"] if f.startswith("--")]) == 344
    assert set(current["binaries"]) == {
        "vulkan",
        "hip",
        "stable_vulkan",
        "stable_hip",
    }
    hashes = {entry["help_sha256"] for entry in current["binaries"].values()}
    assert hashes == {
        "d56492216fc0c9d191325276436941a8e2e19345f655f37698f7b8a1c74498bf"
    }
    for profile in _profiles():
        for arg in profile.extra_args:
            if arg.startswith("--"):
                assert arg.split("=", 1)[0] in current["flags"], (
                    profile.source_file,
                    arg,
                )


# --------------------------------------------------------------------- Qwen4


def test_qwen4_profile_isolation_and_defaults() -> None:
    profiles = _profiles()
    p = match_profile("Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf", profiles, "qwen4exp")
    assert p.source_file == "qwen4.yaml"
    assert p.arch_fallback == []
    assert p.min_llama_build == 12969
    assert p.max_context == 1048576
    assert p.recommended_kv_quant == "q8_0"
    assert p.performance_target == "safe"
    assert p.ngram_method == "ngram-map-k4v"
    assert "--jinja" in p.extra_args
    assert "--reasoning-preserve" in p.extra_args
    assert p.sampling["chat"] == p.sampling["coding"]
    assert p.sampling["chat"]["temperature"] == 1.0
    assert p.sampling["chat"]["top_p"] == 0.95
    assert p.sampling["chat"]["top_k"] == 20
    assert p.sampling["chat"]["presence_penalty"] == 0.0

    # Other Qwen4 spellings & MoE class name route to qwen4.yaml.
    for name in (
        "Qwen4-9B-Q8_0.gguf",
        "Qwen-4-35B-A3B-Q4_K_M.gguf",
        "Qwen_4_35B_A3B.gguf",
        "Qwen4Moe-35B-A3B-Q6_K.gguf",
    ):
        assert match_profile(name, profiles, "qwen4exp").source_file == "qwen4.yaml", name

    # Qwen3.8-Flash-Next preview spellings and opaque qwen4exp files stay isolated.
    for name in (
        "Qwen3.8-Flash-Next-UD-Q2_K_XL.gguf",
        "qwen4-exp-preview.gguf",
        "qwen4_exp_preview.gguf",
        "qwen4exp-preview.gguf",
        "opaque-preview.gguf",
    ):
        assert (
            match_profile(name, profiles, "qwen4exp").source_file
            == "qwen3_8_flash_next.yaml"
        ), name


def test_qwen4_pretokenizer_and_dense_ffn_build_floors_and_moe_detection(
    tmp_path: Path, monkeypatch
) -> None:
    # Renamed / opaque Qwen4 MoE GGUF still gets the b12969+ floor via tokenizer.ggml.pre.
    qwen4_moe = _fake_model_md(
        tmp_path,
        "Renamed-35B-A3B-Q6_K",
        48.6,
        {
            "general.architecture": "qwen4exp",
            "general.name": "Qwen4-35B-A3B",
            "tokenizer.ggml.pre": "qwen4",
            "qwen4exp.block_count": 41,
            "qwen4exp.context_length": 1048576,
            "qwen4exp.expert_count": 256,
            "qwen4exp.expert_used_count": 8,
            "qwen4exp.nextn_predict_layers": 1,
            "__mtp_scan__": "found",
        },
    )
    assert tuner._moe_expert_count(qwen4_moe) == 256
    assert not tuner._is_dense_qwen4exp(qwen4_moe.metadata)
    # Official Qwen4 embedded MTP (tokenizer.ggml.pre == "qwen4") is enabled.
    assert not tuner.qwen4exp_mtp_draft_unusable(qwen4_moe)
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 12968)
    ok, msg, _ = tuner.check_model_build(qwen4_moe, "x")
    assert not ok and "b12969+" in msg and "qwen4" in msg and "PR #33626" in msg
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 12969)
    ok, warn, _ = tuner.check_model_build(qwen4_moe, "x")
    assert ok and warn == ""

    # build_command emits --spec-type draft-mtp with draft_max=2 for Qwen4.
    from test_smoke import _fake_system

    qwen4_profile = match_profile("Qwen4-35B-A3B-UD-Q6_K_XL.gguf", _profiles(), "qwen4exp")
    cfg = tuner.compute_config(
        qwen4_moe,
        _fake_system(vram_total=48, vram_free=46, ram_total=64, ram_free=48),
        qwen4_profile,
        user_ctx=16384,
    )
    cmd = tuner.build_command(
        qwen4_moe, cfg, qwen4_profile, enable_speculative=True, enable_ngram=True
    )
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp,ngram-map-k4v"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "2"

    # Legacy Qwen3.8-Flash-Next uses tokenizer.ggml.pre == "qwen35": allowed below b12969,
    # and its embedded MTP stays guarded against GGML_ASSERT(buffer).
    flash_next_mtp = _fake_model_md(
        tmp_path,
        "Qwen3.8-Flash-Next-MTP-Q2_K",
        78.0,
        {
            "general.architecture": "qwen4exp",
            "tokenizer.ggml.pre": "qwen35",
            "qwen4exp.block_count": 49,
            "qwen4exp.expert_count": 512,
            "qwen4exp.expert_used_count": 10,
            "qwen4exp.nextn_predict_layers": 1,
            "__mtp_scan__": "found",
        },
    )
    assert tuner.qwen4exp_mtp_draft_unusable(flash_next_mtp)
    flash_next = _fake_model_md(
        tmp_path,
        "Qwen3.8-Flash-Next-Q2_K",
        78.0,
        {
            "general.architecture": "qwen4exp",
            "tokenizer.ggml.pre": "qwen35",
            "qwen4exp.block_count": 48,
            "qwen4exp.expert_count": 512,
            "qwen4exp.expert_used_count": 10,
        },
    )
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 12942)
    assert tuner.check_model_build(flash_next, "x")[0]

    # Dense Qwen4 (explicit expert_count=0 or omitted expert keys with feed_forward_length):
    # must NOT be misclassified as MoE by _KNOWN_MOE_ARCHS, and requires b12969+.
    for label, md in (
        (
            "explicit-zero",
            {
                "general.architecture": "qwen4exp",
                "qwen4exp.block_count": 36,
                "qwen4exp.expert_count": 0,
                "qwen4exp.feed_forward_length": 12288,
            },
        ),
        (
            "omitted-experts",
            {
                "general.architecture": "qwen4exp",
                "qwen4exp.block_count": 36,
                "qwen4exp.feed_forward_length": 12288,
            },
        ),
    ):
        dense = _fake_model_md(tmp_path, f"Dense-{label}", 10.0, md)
        assert tuner._is_dense_qwen4exp(dense.metadata), label
        assert tuner._moe_expert_count(dense) == 0, label
        monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 12968)
        ok, msg, _ = tuner.check_model_build(dense, "x")
        assert not ok and "b12969+" in msg and "PR #33626" in msg, (label, msg)
        monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 12969)
        assert tuner.check_model_build(dense, "x")[0], label

    # Stripped stub omitting both expert keys and feed_forward_length retains MoE fallback.
    stub = _fake_model_md(tmp_path, "Opaque-Stub", 20.0, {"general.architecture": "qwen4exp"})
    assert not tuner._is_dense_qwen4exp(stub.metadata)
    assert tuner._moe_expert_count(stub) == 2


# ----------------------------------------- Generic mmproj metadata pairing


def test_generic_unsloth_mmproj_pairs_via_general_name_without_false_positives(
    tmp_path: Path,
) -> None:
    assert scanner._normalize_mmproj("mmproj-F32.gguf") == ""
    assert scanner._normalize_mmproj("mmproj-BF16.gguf") == ""
    assert scanner._normalize_mmproj("mmproj.gguf") == ""

    mm_bf16 = tmp_path / "mmproj-BF16.gguf"
    mm_f32 = tmp_path / "mmproj-F32.gguf"
    _write_gguf_with_name(mm_bf16, "Qwen4-35B-A3B")
    _write_gguf_with_name(mm_f32, "Qwen4-35B-A3B")

    model = tmp_path / "Qwen4-35B-A3B-UD-Q6_K_XL.gguf"
    _write_gguf_with_name(model, "Qwen4-35B-A3B", arch="qwen4exp")

    # Precision tie-break prefers F32 over BF16.
    ranked = scanner._find_mmproj_candidates(model, [mm_bf16, mm_f32])
    assert ranked == [mm_f32, mm_bf16]
    assert scanner._find_mmproj(model, [mm_bf16, mm_f32]) == mm_f32
    assert scanner.is_mmproj_compatible(model, mm_f32)

    # Explicit filename-matched projector still beats generic metadata match.
    explicit = tmp_path / "mmproj-Qwen4-35B-A3B-BF16.gguf"
    _write_gguf_with_name(explicit, "Qwen4-35B-A3B")
    assert scanner._find_mmproj(model, [mm_f32, explicit]) == explicit

    # Renamed model file pairs via its own general.name metadata.
    renamed = tmp_path / "custom-quant.gguf"
    renamed_md = {"general.architecture": "qwen4exp", "general.name": "Qwen4-35B-A3B"}
    assert scanner._find_mmproj(renamed, [mm_f32], model_md=renamed_md) == mm_f32
    assert scanner.is_mmproj_compatible(renamed, mm_f32, model_md=renamed_md)

    # Different size or different family must NOT match.
    wrong_size = tmp_path / "Qwen4-9B-UD-Q6_K_XL.gguf"
    other_family = tmp_path / "Qwen3.8-27B-UD-Q6_K_XL.gguf"
    assert scanner._find_mmproj(wrong_size, [mm_f32]) is None
    assert not scanner.is_mmproj_compatible(wrong_size, mm_f32)
    assert scanner._find_mmproj(other_family, [mm_f32]) is None
    assert not scanner.is_mmproj_compatible(other_family, mm_f32)

    # Empty / non-GGUF generic file stays unpaired.
    empty_mm = tmp_path / "mmproj-F16.gguf"
    empty_mm.write_bytes(b"")
    assert scanner._find_mmproj(model, [empty_mm]) is None


# -------------------------------------------- Re-checked blocker bounds


def test_b12977_rechecked_blocker_bounds() -> None:
    assert tuner._DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD >= 12977
    assert tuner._QWEN4EXP_MTP_HEAD_VERIFIED_BUILD >= 12977
