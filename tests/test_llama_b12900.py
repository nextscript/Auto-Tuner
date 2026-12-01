"""b12900 audit (1.1.0-dev): complete llama-server value/alias flag tables,
live --help option parser & GUI flag browser, Expert Panel b12900 controls,
MiniCPM5 MoE (b12847), Apertus v1.5 (b12898), LFM3 Hadamard (b12884),
Mellum 2.1 MTP (b11695), and repo layout verification."""

from __future__ import annotations

import json
from pathlib import Path

import app_settings
import diagnostics
import qt_launcher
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


def test_b12900_manifest_matches_b12811_and_covers_all_profile_flags() -> None:
    current = _manifest("b12900")
    previous = _manifest("b12811")
    assert current["tag"] == "b12900"
    assert current["commit"] == "441d04598"
    assert set(current["flags"]) == set(previous["flags"])
    assert len(current["flags"]) == 430
    assert len([f for f in current["flags"] if f.startswith("--")]) == 344
    assert set(current["binaries"]) == {"vulkan", "hip"}
    for profile in _profiles():
        for arg in profile.extra_args:
            if arg.startswith("--"):
                assert arg.split("=", 1)[0] in current["flags"], (
                    profile.source_file,
                    arg,
                )


# ------------------------------------------------------- flag tables & merge


def test_value_flags_with_duplicate_numeric_values_never_drop_second_value(
    tmp_path: Path,
) -> None:
    """Two distinct value flags sharing the same value must both keep their values."""
    model = _fake_model_md(tmp_path, "demo-Q4_K_M", 2.0, {"general.architecture": "llama"})
    profile = match_profile(model.name, _profiles(), "llama")
    cfg = tuner.TunedConfig(
        ctx=4096,
        ngl=99,
        cache_k="q8_0",
        cache_v="q8_0",
        threads=4,
        batch_threads=4,
        batch=512,
        ubatch=256,
        flash_attn=True,
        sampling=dict(profile.sampling["chat"]),
        extra_cli_flags=[
            "--xtc-probability",
            "0.5",
            "--xtc-threshold",
            "0.5",
            "--sleep-idle-seconds",
            "300",
            "--sse-ping-interval",
            "300",
            "--control-vector-layer-range",
            "1",
            "12",
        ],
    )
    cmd = tuner.build_command(model, cfg, profile, server_binary="llama-server")
    assert cmd[cmd.index("--xtc-probability") + 1] == "0.5"
    assert cmd[cmd.index("--xtc-threshold") + 1] == "0.5"
    assert cmd[cmd.index("--sleep-idle-seconds") + 1] == "300"
    assert cmd[cmd.index("--sse-ping-interval") + 1] == "300"
    idx = cmd.index("--control-vector-layer-range")
    assert cmd[idx + 1 : idx + 3] == ["1", "12"]


def test_two_value_flag_pruned_cleanly_on_older_binary() -> None:
    cmd = [
        "llama-server",
        "-m",
        "m.gguf",
        "--control-vector-layer-range",
        "2",
        "10",
        "-c",
        "4096",
    ]
    kept, removed = tuner._filter_command_for_supported_flags(
        cmd, {"-m", "--model", "-c", "--ctx-size"}
    )
    assert kept == ["llama-server", "-m", "m.gguf", "-c", "4096"]
    assert removed == ["--control-vector-layer-range 2 10"]


def test_merge_alias_groups_deduplicate_legacy_and_modern_spellings(
    tmp_path: Path,
) -> None:
    model = _fake_model_md(tmp_path, "demo-Q4_K_M", 2.0, {"general.architecture": "llama"})
    profile = match_profile(model.name, _profiles(), "llama")
    cfg = tuner.TunedConfig(
        ctx=4096,
        ngl=99,
        cache_k="q8_0",
        cache_v="q8_0",
        threads=4,
        batch_threads=4,
        batch=512,
        ubatch=256,
        flash_attn=True,
        sampling=dict(profile.sampling["chat"]),
        extra_cli_flags=["--ui-config", '{"a":1}', "--webui-config", '{"b":2}'],
    )
    cmd = tuner.build_command(model, cfg, profile, server_binary="llama-server")
    assert "--ui-config" in cmd
    assert "--webui-config" not in cmd


def test_parse_server_help_options_parses_sections_and_removed_flags() -> None:
    sample = """
----- common params -----

-t,    --threads N                      number of CPU threads
                                        (env: LLAMA_ARG_THREADS)
--swa-full                              use full-size SWA cache (default: false)

----- speculative params -----

--draft, --draft-max N                  the argument has been removed. use --spec-draft-n-max
--spec-draft-sampling {greedy,probabilistic}
                                        how the draft is sampled
"""
    opts = tuner.parse_server_help_options(sample)
    by_primary = {o.primary_flag: o for o in opts}
    assert by_primary["--threads"].section == "common params"
    assert by_primary["--threads"].takes_value is True
    assert "-t" in by_primary["--threads"].flags
    assert by_primary["--swa-full"].takes_value is False
    assert by_primary["--draft"].is_removed is True
    assert by_primary["--spec-draft-sampling"].section == "speculative params"
    assert by_primary["--spec-draft-sampling"].takes_value is True


# --------------------------------------------------------- new architectures


def test_minicpm5_moe_profile_and_b12847_floor(tmp_path: Path, monkeypatch) -> None:
    profiles = _profiles()
    p = match_profile("MiniCPM5-15B-A2.5B-Q4_K_M", profiles, "minicpm5_moe")
    assert p.source_file == "minicpm5-moe.yaml"
    assert p.min_llama_build == 12847
    assert p.max_context == 131072
    assert "--jinja" in p.extra_args
    assert "minicpm5_moe" in tuner._KNOWN_MOE_ARCHS

    # Arch-authoritative isolation: renamed GGUF still picks minicpm5-moe.yaml,
    # while dense MiniCPM5-1B / 2B keep their own profiles.
    assert match_profile("renamed", profiles, "minicpm5_moe").source_file == "minicpm5-moe.yaml"
    assert match_profile("MiniCPM5-1B-Q4_K_M", profiles, "llama").source_file == "minicpm5.yaml"
    assert match_profile("MiniCPM5-2B-Q4_K_M", profiles, "llama").source_file == "minicpm5-2b.yaml"

    model = _fake_model_md(
        tmp_path, "renamed-Q4_K_M", 8.0, {"general.architecture": "minicpm5_moe"}
    )
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 12846)
    ok, msg, _ = tuner.check_model_build(model, "x")
    assert not ok and "b12847+" in msg and "minicpm5_moe" in msg
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 12847)
    assert tuner.check_model_build(model, "x")[0]


def test_apertus_profile_and_v15_vocab_size_out_floor(tmp_path: Path, monkeypatch) -> None:
    profiles = _profiles()
    p = match_profile("Apertus-v1.5-8B-Q8_0", profiles, "apertus")
    assert p.source_file == "apertus.yaml"
    assert p.max_context == 262144
    assert p.sampling["chat"]["temperature"] == 0.8
    assert p.sampling["chat"]["top_p"] == 0.9
    assert "--jinja" in p.extra_args
    assert match_profile("renamed", profiles, "apertus").source_file == "apertus.yaml"

    # Apertus v1.5 GGUF carrying apertus.vocab_size_out enforces b12898+.
    v15 = _fake_model_md(
        tmp_path,
        "Apertus-v1.5-8B-Q8_0",
        8.0,
        {"general.architecture": "apertus", "apertus.vocab_size_out": 131072},
    )
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 12897)
    ok, msg, _ = tuner.check_model_build(v15, "x")
    assert not ok and "b12898+" in msg and "vocab_size_out" in msg
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 12898)
    assert tuner.check_model_build(v15, "x")[0]

    # Apertus v1.0 without vocab_size_out is not blocked by b12898.
    v10 = _fake_model_md(
        tmp_path, "Apertus-8B-Instruct-2509-Q8_0", 8.0, {"general.architecture": "apertus"}
    )
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 12800)
    assert tuner.check_model_build(v10, "x")[0]


def test_lfm3_prism_hadamard_requires_b12884(tmp_path: Path, monkeypatch) -> None:
    model = _fake_model_md(
        tmp_path,
        "LFM3-1.7B-Q2_0-Hadamard",
        1.5,
        {
            "general.architecture": "lfm3",
            "prism.hadamard.block_size": 32,
            "__ggml_types__": [0, 42],
        },
    )
    monkeypatch.setattr(tuner, "_runtime_has_required_markers", lambda _b, _m: True)
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 12883)
    ok, msg, _ = tuner.check_model_build(model, "x")
    assert not ok and "b12884+" in msg and "PR #33387" in msg
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 12884)
    assert tuner.check_model_build(model, "x")[0]


def test_mellum_2_1_profile_and_mtp_b11695_floor(tmp_path: Path, monkeypatch) -> None:
    profiles = _profiles()
    p = match_profile("Mellum2.1-12B-A2.5B-Thinking-BF16", profiles, "mellum")
    assert p.source_file == "mellum.yaml"
    assert "--jinja" in p.extra_args
    assert p.ngram_method == "ngram-map-k4v"
    assert match_profile("renamed", profiles, "mellum").source_file == "mellum.yaml"

    draft = _fake_model_md(
        tmp_path,
        "mtp-Mellum2.1-12B-A2.5B-Thinking-BF16",
        1.5,
        {
            "general.architecture": "mellum",
            "mellum.block_count": 29,
            "mellum.nextn_predict_layers": 1,
            "__mtp_scan__": "found",
            "__min_block_index__": 28,
            "__max_block_index__": 28,
            "__root_tensors__": ["token_embd.weight", "output_norm.weight", "output.weight"],
        },
    )
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 11694)
    ok, msg, _ = tuner.check_draft_model_build(draft, "x")
    assert not ok and "b11695+" in msg and "Mellum" in msg
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 11695)
    assert tuner.check_draft_model_build(draft, "x")[0]


def test_dflash_target_hidden_size_reverified_on_b12900() -> None:
    assert tuner._DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD >= 12900


# ---------------------------------------------- ExpertPanel b12900 controls


def test_expert_b12900_flags_and_quote_preserving_split() -> None:
    assert "xhigh" in app_settings._VALID_REASONING
    assert "max" in app_settings._VALID_REASONING

    assert qt_launcher._split_extra_cli_flags(
        r'--reasoning-budget-message "Time is up" --path C:\models\foo'
    ) == ["--reasoning-budget-message", "Time is up", "--path", r"C:\models\foo"]

    out = qt_launcher._expert_extras_from_values(
        {
            "jinja": True,
            "chat_agent": "ui-agent",
            "kv_unified": "on",
            "backend_sampling": True,
            "swa_full": True,
            "no_warmup": True,
            "connect": True,
            "sleep_idle_seconds": 600,
            "spec_draft_sampling": "probabilistic",
            "spec_draft_n_ubatch": 128,
            "reasoning": "xhigh",
            "reasoning_format": "deepseek",
            "think_budget": 1024,
            "extras": '--cors-origins "http://localhost:3000"',
        }
    )
    assert "--jinja" in out
    assert "--ui-agent" in out
    assert "--kv-unified" in out
    assert "--backend-sampling" in out
    assert "--swa-full" in out
    assert "--no-warmup" in out
    assert "--connect" in out
    assert out[out.index("--sleep-idle-seconds") + 1] == "600"
    assert out[out.index("--spec-draft-sampling") + 1] == "probabilistic"
    assert out[out.index("--spec-draft-n-ubatch") + 1] == "128"
    assert out[out.index("--reasoning-format") + 1] == "deepseek"
    assert '{"reasoning_effort":"xhigh"}' in out
    assert out[out.index("--cors-origins") + 1] == "http://localhost:3000"


def test_diagnostics_redacts_short_hft_token() -> None:
    secret = "hf_supersecret1234567890"
    text = diagnostics._redact_support_text(
        f"llama-server -hft {secret} --port 8080", []
    )
    assert secret not in text and "-hft <redacted>" in text


def test_reorganized_repo_layout_has_tests_scripts_and_scan_models() -> None:
    assert (ROOT / "tests" / "conftest.py").is_file()
    assert (ROOT / "scripts" / "merge_mtp_head.py").is_file()
    assert (ROOT / "scripts" / "publish_benchmarks.py").is_file()
    assert (ROOT / "scan models" / "get_metadata.py").is_file()
    assert (ROOT / "docs" / "images" / "image.png").is_file()
    assert not list(ROOT.glob("test_*.py"))


def test_flags_browser_dialog_and_expert_panel_roundtrip() -> None:
    import os
    import pytest

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_widgets = pytest.importorskip("PyQt6.QtWidgets")
    app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    assert app is not None

    options = [
        tuner.ServerHelpOption(
            section="common params",
            flags=("-t", "--threads"),
            value_hint="N",
            description="number of CPU threads",
        ),
        tuner.ServerHelpOption(
            section="example-specific params",
            flags=("--ui-agent",),
            value_hint="",
            description="enable agent mode in Llama Chat",
        ),
    ]
    dlg = qt_launcher.LlamaFlagsBrowserDialog(options, binary_label="llama-server (b12900)")
    assert dlg._list.count() == 2
    dlg._search.setText("agent")
    assert dlg._list.count() == 1
    dlg._accept_current()
    assert dlg.selected_tokens() == ["--ui-agent"]
    dlg.close()

    parent = qt_widgets.QWidget()
    panel = qt_launcher.ExpertPanel(parent)
    cfg = tuner.TunedConfig(
        ctx=8192,
        ngl=99,
        cache_k="q8_0",
        cache_v="q8_0",
        threads=4,
        batch_threads=4,
        batch=512,
        ubatch=256,
        flash_attn=True,
        extra_cli_flags=[
            "--jinja",
            "--ui-agent",
            "--kv-unified",
            "--backend-sampling",
            "--swa-full",
            "--no-warmup",
            "--connect",
            "--sleep-idle-seconds",
            "120",
            "--spec-draft-sampling",
            "probabilistic",
            "--spec-draft-n-ubatch",
            "64",
            "--reasoning-format",
            "deepseek",
            "--reasoning-effort",
            "xhigh",
            "--cors-origins",
            "http://localhost:3000",
        ],
    )
    panel._populate_from_cfg(cfg)
    vals = panel._widgets_to_values()
    assert vals["chat_agent"] == "ui-agent"
    assert vals["kv_unified"] == "on"
    assert vals["backend_sampling"] is True
    assert vals["swa_full"] is True
    assert vals["no_warmup"] is True
    assert vals["connect"] is True
    assert vals["sleep_idle_seconds"] == 120
    assert vals["spec_draft_sampling"] == "probabilistic"
    assert vals["spec_draft_n_ubatch"] == 64
    assert vals["reasoning_format"] == "deepseek"
    assert vals["reasoning"] == "xhigh"
    assert vals["extras"] == "--cors-origins http://localhost:3000"
    parent.close()
