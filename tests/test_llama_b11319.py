"""b11319's image/DFlash2 recheck bounds the historical combination gate."""

import json
from pathlib import Path

import pytest

import tuner
from settings_loader import load_profiles, match_profile
from test_kv_policy import _model

ROOT = Path(__file__).resolve().parent.parent


def _qwen_vision_dflash2(tmp_path):
    model = _model(tmp_path)
    model.name = "Qwen3.8-27B"
    model.metadata["general.architecture"] = "qwen35"
    model.mmproj = tmp_path / "mmproj.gguf"
    draft = _model(tmp_path)
    draft.metadata = {
        "general.architecture": "dflash",
        "dflash.conv_kernel_size": 2,
        "dflash.conv_group_size": 16,
        "dflash.selector_rank": 256,
        "dflash.selector_top_k": 16,
    }
    profile = match_profile(model.name, load_profiles(ROOT / "settings"), "qwen35")
    config = tuner.TunedConfig(
        ctx=4096,
        ngl=0,
        threads=4,
        batch_threads=4,
        batch=256,
        ubatch=128,
        cache_k="q8_0",
        cache_v="q8_0",
        flash_attn=True,
    )
    config.sampling = profile.sampling["chat"]
    return model, draft, profile, config


@pytest.mark.parametrize("build", [10896, 11249, 11302, 11318])
def test_unqualified_affected_builds_still_block_image_dflash2(
    tmp_path, monkeypatch, build
):
    model, draft, profile, config = _qwen_vision_dflash2(tmp_path)
    monkeypatch.setattr(tuner, "_probe_binary_build_number", lambda _: build)
    monkeypatch.setattr(
        tuner, "_probe_supported_flags", lambda _: {"--spec-type", "--mmproj"}
    )
    with pytest.raises(ValueError, match="cannot reliably combine"):
        tuner.build_command(model, config, profile, draft_model=draft)


@pytest.mark.parametrize("build", [10895, 11319, 11320])
def test_pre_regression_and_qualified_new_builds_allow_image_dflash2(
    tmp_path, monkeypatch, build
):
    model, draft, profile, config = _qwen_vision_dflash2(tmp_path)
    monkeypatch.setattr(tuner, "_probe_binary_build_number", lambda _: build)
    manifest = json.loads(
        (Path(__file__).resolve().parent.parent / "docs/llama-b11319-server-flags.json").read_text()
    )
    monkeypatch.setattr(
        tuner, "_probe_supported_flags", lambda _: set(manifest["flags"])
    )
    command = tuner.build_command(model, config, profile, draft_model=draft)
    assert "--mmproj" in command
    assert command[command.index("--spec-type") + 1] == "draft-dflash"
    assert "-md" in command


def test_b11319_manifest_and_qualification_floor():
    root = Path(__file__).resolve().parent.parent
    current = json.loads((root / "docs/llama-b11319-server-flags.json").read_text())
    previous = json.loads((root / "docs/llama-b11302-server-flags.json").read_text())
    assert current["tag"] == "b11319"
    assert current["commit"] == "3ec4df42d9c1d4de896c886ebc65fad2e6e29fa4"
    assert current["flags"] == previous["flags"]
    assert tuner.QWEN35_VISION_DFLASH2_BROKEN_SINCE == 10896
    assert tuner.QWEN35_VISION_DFLASH2_FIXED_SINCE == 11319
