"""b10930 audit: unchanged CLI surface vs b10901."""

import json
from pathlib import Path

import tuner

ROOT = Path(__file__).resolve().parent.parent


def _manifest(tag: str) -> dict:
    return json.loads(
        (ROOT / f"docs/llama-{tag}-server-flags.json").read_text(encoding="utf-8")
    )


def test_pinned_b10930_manifest_matches_b10901_surface():
    manifest = _manifest("b10930")
    assert manifest["tag"] == "b10930"
    assert manifest["commit"] == "56381e407c0ccfb3a6f71e668a27a901001d22ce"
    flags = set(manifest["flags"])
    # No commit between b10901 and b10930 touches common/arg.cpp: the local
    # HIP and Vulkan help texts are byte-identical to b10901.
    assert flags == set(_manifest("b10901")["flags"])
    assert len(flags) == 415 and sum(f.startswith("--") for f in flags) == 328
    assert "--rpc" not in flags  # local GGML_RPC=OFF, not an upstream removal
    hashes = {b["help_sha256"] for b in manifest["binaries"].values()}
    assert set(manifest["binaries"]) == {"vulkan", "hip"} and len(hashes) == 1
    assert not flags.intersection(tuner._LEGACY_LOAD_MODES)
