"""b10948 audit: help-text-only CLI change and the still-open vision+DFlash2 gate."""

import json
from pathlib import Path

import tuner
from settings_loader import load_profiles

ROOT = Path(__file__).resolve().parent.parent


def _manifest(tag: str) -> dict:
    return json.loads(
        (ROOT / f"docs/llama-{tag}-server-flags.json").read_text(encoding="utf-8")
    )


def _profiles():
    return load_profiles(ROOT / "settings")


def _config():
    return tuner.TunedConfig(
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


def test_pinned_b10948_manifest_keeps_the_b10930_option_set():
    manifest = _manifest("b10948")
    assert manifest["tag"] == "b10948"
    assert manifest["commit"] == "5f436dddb440a288ee5611d7d1eca564a6aca9f4"
    flags = set(manifest["flags"])
    # PR #28736 (common_schema) only rewrote the -j/--json-schema and
    # -jf/--json-schema-file help sentences; no option was added or removed.
    assert flags == set(_manifest("b10930")["flags"])
    assert {"-j", "--json-schema", "-jf", "--json-schema-file"} <= flags
    assert len(flags) == 415 and sum(f.startswith("--") for f in flags) == 328
    assert "--rpc" not in flags  # local GGML_RPC=OFF, not an upstream removal
    binaries = manifest["binaries"]
    assert set(binaries) == {"vulkan", "hip"}
    hashes = {b["help_sha256"] for b in binaries.values()}
    assert len(hashes) == 1  # one shared help text for both backends
    previous = {b["help_sha256"] for b in _manifest("b10930")["binaries"].values()}
    assert hashes != previous  # the help wording did change, the surface did not
    assert not flags.intersection(tuner._LEGACY_LOAD_MODES)


def test_no_bundled_profile_relies_on_the_removed_grammar_helpers():
    # examples/json_schema_to_grammar.py, regex_to_grammar.py and
    # ts-type-to-grammar.sh were deleted upstream in this range.
    for profile in _profiles():
        joined = " ".join(profile.extra_args)
        assert "json_schema_to_grammar" not in joined, profile.source_file
        assert "--json-schema" not in joined, profile.source_file
        assert "--grammar" not in joined, profile.source_file
