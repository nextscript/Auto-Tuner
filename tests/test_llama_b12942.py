"""b12942 audit (1.1.0-dev): CLI flag parity with b12900 across fresh Windows
Vulkan & HIP builds, Amazon Ergo (b12938, PR #33485), Cloudflare Clef-Omni
(b12920, PR #33354), OVHaiLLM Olala v1.0 Mini (b12935 parser / PR #33432 gate),
lifted GLM-5.3-Flash mainline blocker (glm5-next b11279+ / glm5v / MTP b11474+),
and re-verified blocker bounds (dflash target_hidden_size & qwen4exp MTP)."""

from __future__ import annotations

import json
from pathlib import Path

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


# ------------------------------------------------------------------ manifest


def test_b12942_manifest_matches_b12900_and_covers_all_profile_flags() -> None:
    current = _manifest("b12942")
    previous = _manifest("b12900")
    assert current["tag"] == "b12942"
    assert current["commit"] == "111f42974"
    assert set(current["flags"]) == set(previous["flags"])
    assert len(current["flags"]) == 430
    assert len([f for f in current["flags"] if f.startswith("--")]) == 344
    assert set(current["binaries"]) == {"vulkan", "hip"}
    assert (
        current["binaries"]["vulkan"]["help_sha256"]
        == current["binaries"]["hip"]["help_sha256"]
    )
    for profile in _profiles():
        for arg in profile.extra_args:
            if arg.startswith("--"):
                assert arg.split("=", 1)[0] in current["flags"], (
                    profile.source_file,
                    arg,
                )


# -------------------------------------------------------------- Amazon Ergo


def test_amazon_ergo_profile_build_floor_and_swa_kv_accounting(
    tmp_path: Path, monkeypatch
) -> None:
    profiles = _profiles()
    p = match_profile("Amazon-FMR-Ergo-MXFP4-00001-of-00012.gguf", profiles, "ergo")
    assert p.source_file == "ergo.yaml"
    assert p.min_llama_build == 12938
    assert p.max_context == 1048576
    assert p.recommended_kv_quant == "q8_0"
    assert p.performance_target == "throughput"
    assert "--jinja" in p.extra_args
    assert p.sampling["chat"]["temperature"] == 1.0
    assert p.sampling["chat"]["top_p"] == 0.99
    assert "ergo" in tuner._KNOWN_MOE_ARCHS

    # Arch-authoritative isolation: renamed GGUF matches ergo.yaml, while
    # unrelated filenames containing "ergonomic" stay on default/their own profile.
    assert match_profile("renamed-1T.gguf", profiles, "ergo").source_file == "ergo.yaml"
    assert match_profile("ergonomic-7B-Q4_K_M.gguf", profiles, "llama").source_file != "ergo.yaml"

    # Build floor: b12937 refused, b12938 allowed.
    swa_pattern = [(i + 1) % 4 != 0 for i in range(64)]
    ergo_model = _fake_model_md(
        tmp_path,
        "Ergo-MXFP4",
        622.0,
        {
            "general.architecture": "ergo",
            "ergo.block_count": 64,
            "ergo.context_length": 1048576,
            "ergo.embedding_length": 8192,
            "ergo.attention.head_count": 64,
            "ergo.attention.head_count_kv": 8,
            "ergo.attention.key_length": 128,
            "ergo.attention.value_length": 128,
            "ergo.attention.sliding_window": 512,
            "ergo.attention.sliding_window_pattern": swa_pattern,
            "ergo.expert_count": 256,
            "ergo.expert_used_count": 8,
        },
    )
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 12937)
    ok, msg, _ = tuner.check_model_build(ergo_model, "x")
    assert not ok and "b12938+" in msg and "ergo" in msg
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 12938)
    assert tuner.check_model_build(ergo_model, "x")[0]

    # SWA KV math: only 16 of 64 layers (every 4th) scale with full context.
    full_64 = _fake_model_md(
        tmp_path,
        "Ergo-Full-Ref",
        622.0,
        {
            "general.architecture": "ergo",
            "ergo.block_count": 64,
            "ergo.context_length": 1048576,
            "ergo.embedding_length": 8192,
            "ergo.attention.head_count": 64,
            "ergo.attention.head_count_kv": 8,
            "ergo.attention.key_length": 128,
            "ergo.attention.value_length": 128,
        },
    )
    kv_swa = sum(tuner.kv_per_token_parts_mb_from_metadata(ergo_model.metadata))
    kv_full = sum(tuner.kv_per_token_parts_mb_from_metadata(full_64.metadata))
    assert kv_swa > 0 and abs(kv_swa - kv_full * 0.25) < 1e-6


# --------------------------------------------------------------- Clef-Omni


def test_clef_omni_profile_decision_floor_and_single_batch(
    tmp_path: Path, monkeypatch
) -> None:
    profiles = _profiles()
    p = match_profile("Clef-Omni-30B-A3B-Q4_K_M.gguf", profiles, "clef-omni")
    assert p.source_file == "clef-omni.yaml"
    assert p.min_llama_build == 12920
    assert p.draft_max == 0
    assert "clef-omni" in tuner._KNOWN_MOE_ARCHS
    assert match_profile("renamed.gguf", profiles, "clef-omni").source_file == "clef-omni.yaml"
    # Classic Clef stays isolated on clef.yaml.
    assert match_profile("Clef-Flash-Q4_K_M.gguf", profiles, "clef").source_file == "clef.yaml"

    model = _fake_model_md(
        tmp_path,
        "Clef-Omni-Q4_K_M",
        16.0,
        {
            "general.architecture": "clef-omni",
            "clef-omni.decision.type": "cloudflare-clef-omni",
            "clef-omni.expert_count": 128,
            "clef-omni.expert_used_count": 8,
        },
    )
    assert tuner.decision_model_type(model) == "cloudflare-clef-omni"
    assert tuner.single_batch_prompt_tokens(model) == tuner.SINGLE_BATCH_PROMPT_TOKENS

    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 12919)
    ok, msg, _ = tuner.check_model_build(model, "x")
    assert not ok and "b12920+" in msg
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 12920)
    assert tuner.check_model_build(model, "x")[0]


# --------------------------------------------------------- OVHaiLLM Olala


def test_olala_profile_gates_on_arch_marker_not_parser_name() -> None:
    profiles = _profiles()
    p = match_profile("Olala-v1.0-mini-7A1B-Q8_0.gguf", profiles, "olala")
    assert p.source_file == "olala.yaml"
    assert p.max_context == 32768
    assert p.sampling["chat"]["temperature"] == 0.8
    assert p.sampling["chat"]["top_p"] == 0.9
    assert p.sampling["chat"]["top_k"] == 40
    assert "--jinja" in p.extra_args
    assert "olala" in tuner._KNOWN_MOE_ARCHS
    # Must NOT gate on bare "olala" because common/parsers/olala.cpp landed in b12935.
    assert p.required_runtime_markers == ["attention.tpa_rank"]
    assert match_profile("renamed.gguf", profiles, "olala").source_file == "olala.yaml"


# ------------------------------------- Lifted GLM-5.3-Flash mainline blocker


def test_glm53_flash_mainline_blocker_lifted_and_legacy_fork_guarded(
    tmp_path: Path, monkeypatch
) -> None:
    profiles = _profiles()
    p = match_profile("GLM-5.3-Flash-UD-IQ4_XS.gguf", profiles, "glm5-next")
    assert p.source_file == "glm-5_3_flash.yaml"
    assert p.min_llama_build == 11279
    assert p.max_context == 1048576
    assert p.required_runtime_markers == []

    # Mainline glm5-next + glm5v projector: blocked on b11278, allowed on b11279+.
    mmproj = tmp_path / "mmproj-GLM-5.3-Flash.gguf"
    mmproj.write_bytes(b"")
    mainline = _fake_model_md(
        tmp_path,
        "GLM-5.3-Flash-Q4_K_M",
        160.0,
        {"general.architecture": "glm5-next"},
    )
    mainline.mmproj = mmproj
    monkeypatch.setattr(tuner, "_mmproj_projector_type", lambda _m: "glm5v")
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 11278)
    ok, msg, _ = tuner.check_model_build(mainline, "x")
    assert not ok and "b11279+" in msg
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 11279)
    assert tuner.check_model_build(mainline, "x")[0]

    # Embedded MTP on glm5-next requires b11474+ (PR #29928).
    mainline_mtp = _fake_model_md(
        tmp_path,
        "GLM-5.3-Flash-MTP-Q4_K_M",
        165.0,
        {
            "general.architecture": "glm5-next",
            "glm5-next.nextn_predict_layers": 1,
            "__mtp_scan__": "found",
        },
    )
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 11473)
    ok, msg, _ = tuner.check_model_build(mainline_mtp, "x")
    assert not ok and "b11474+" in msg and "PR #29928" in msg
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 11474)
    assert tuner.check_model_build(mainline_mtp, "x")[0]

    # Legacy pre-mainline "glm5next" GGUF (PR #27752) is refused on mainline
    # without the glm5next marker, and allowed on a fork that carries it.
    legacy = _fake_model_md(
        tmp_path,
        "GLM-5.3-Flash-Legacy-Q4_K_M",
        160.0,
        {"general.architecture": "glm5next"},
    )
    monkeypatch.setattr(tuner, "_runtime_has_required_markers", lambda _b, _m: False)
    ok, msg, _ = tuner.check_model_build(legacy, "x")
    assert not ok and "glm5-next" in msg and "PR #27752" in msg
    monkeypatch.setattr(tuner, "_runtime_has_required_markers", lambda _b, _m: True)
    assert tuner.check_model_build(legacy, "x")[0]


# -------------------------------------------- Re-checked blocker bounds


def test_b12942_rechecked_blocker_bounds() -> None:
    assert tuner._DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD >= 12942
    assert tuner._QWEN4EXP_MTP_HEAD_VERIFIED_BUILD >= 12942
