"""Regression & contract tests for AutoTuner v5.7.5 / llama.cpp b13044.

Covers:
1. b13044 server flags JSON integrity & byte-identical --help parity vs b13030.
2. Verified blocker build stamps bumped to b13044 & GGML_TYPE_COUNT=44 ([0, 44)).
3. PR #33698 (b13022+) pipelined Direct I/O note for mmap'd MoE cache uploads.
4. PR #33612 (b13042+) Windows CUDA in-place host expert pinning note (-lm auto).
5. Control API settings shorthand routes, POST/PUT, force_restart, overrides alias,
   and 401/404 error responses.
6. normalize_yarn_attn_factor, model_kv_override_args, detect_execution_backend,
   and hy-v4-flash kpool_select_tail alignment.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import autotuner_version
import settings_loader
import tuner
from control_api import ApiModel, ControlApiError, ControlApiServer
from hardware import GPUInfo, SystemInfo
from scanner import ModelEntry
from test_llama_b13030 import _http_json, _qwen4_entry

ROOT = Path(__file__).resolve().parent.parent


def _cuda_windows_system(
    *, os_name: str = "Windows", backend: str = "cuda", free_ram_gb: float = 20.0
) -> SystemInfo:
    return SystemInfo(
        os_name=os_name,
        cpu_name="Test CPU",
        cpu_cores_physical=16,
        cpu_cores_logical=24,
        total_ram_gb=64.0,
        free_ram_gb=free_ram_gb,
        gpus=[
            GPUInfo(
                index=0,
                name="Test GPU",
                vendor="nvidia" if backend == "cuda" else "amd",
                total_vram_mb=16384,
                free_vram_mb=15000,
                runtime_backend=backend,
                runtime_device="CUDA0" if backend == "cuda" else "ROCm0",
            )
        ],
    )


def _large_moe_entry(tmp_path: Path, size_gb: float = 48.0) -> ModelEntry:
    p = tmp_path / "Qwen4-Large-MoE.gguf"
    p.write_bytes(b"GGUF")
    return ModelEntry(
        path=p,
        name="Qwen4-Large-MoE",
        group="Alibaba/Qwen4",
        size_bytes=int(size_gb * 1024**3),
        metadata={
            "general.architecture": "qwen4exp",
            "tokenizer.ggml.pre": "qwen4",
            "qwen4exp.block_count": 40,
            "qwen4exp.context_length": 262_144,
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
        },
    )


def test_b13044_flags_json_and_verified_blocker_stamps() -> None:
    assert tuple(int(p) for p in autotuner_version.VERSION.split(".")) >= (5, 7, 5)
    assert tuner._QWEN4EXP_MTP_HEAD_VERIFIED_BUILD >= 13044
    assert tuner._DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD >= 13044

    b44 = json.loads(
        (ROOT / "docs" / "llama-b13044-server-flags.json").read_text(encoding="utf-8")
    )
    b30 = json.loads(
        (ROOT / "docs" / "llama-b13030-server-flags.json").read_text(encoding="utf-8")
    )
    assert b44["tag"] == "b13044"
    assert b44["commit"] == "d9fdc03b8"
    assert len(b44["flags"]) == 430
    assert b44["flags"] == b30["flags"]
    assert (
        b44["binaries"]["vulkan"]["help_sha256"]
        == b44["binaries"]["hip"]["help_sha256"]
        == b30["binaries"]["vulkan"]["help_sha256"]
    )
    assert b44["binaries"]["vulkan"]["sha256"] != b30["binaries"]["vulkan"]["sha256"]
    assert b44["binaries"]["hip"]["sha256"] != b30["binaries"]["hip"]["sha256"]
    assert "--reasoning-budget-min" not in b44["flags"]


@pytest.mark.parametrize(
    ("build_number", "free_ram_gb", "expect_dio"),
    [
        (13022, 24.0, True),
        (13044, 24.0, True),
        (13021, 24.0, False),
        (13044, 96.0, False),
    ],
)
def test_pr33698_pipelined_direct_io_note_thresholds(
    tmp_path: Path, build_number: int, free_ram_gb: float, expect_dio: bool
) -> None:
    p = tmp_path / "Qwen3.6-80B-A3B.gguf"
    p.write_bytes(b"GGUF")
    model = ModelEntry(
        path=p,
        name="Qwen3.6-80B-A3B",
        group="Alibaba",
        size_bytes=int(48.0 * 1024**3),
        metadata={
            "general.architecture": "qwen35moe",
            "qwen35moe.block_count": 40,
            "qwen35moe.context_length": 262_144,
            "qwen35moe.embedding_length": 2048,
            "qwen35moe.attention.head_count": 16,
            "qwen35moe.attention.head_count_kv": 2,
            "qwen35moe.attention.key_length": 256,
            "qwen35moe.attention.value_length": 256,
            "qwen35moe.expert_count": 256,
            "qwen35moe.expert_used_count": 8,
            "qwen35moe.full_attention_interval": 4,
            "qwen35moe.ssm.conv_kernel": 4,
            "qwen35moe.ssm.state_size": 128,
            "qwen35moe.ssm.group_count": 16,
            "qwen35moe.ssm.time_step_rank": 32,
            "qwen35moe.ssm.inner_size": 4096,
        },
    )
    sysinfo = _cuda_windows_system(backend="hip", free_ram_gb=free_ram_gb)
    if free_ram_gb > 64.0:
        sysinfo.total_ram_gb = 128.0
    profile = settings_loader.match_profile(
        "Qwen3.6-35B-A3B", settings_loader.load_profiles(ROOT / "settings"), "qwen35moe"
    )
    caps = tuner.RuntimeCapabilities(
        probed=True,
        binary_path="llama-server",
        build_number=build_number,
        supports_moe_cache_mib=True,
    )
    cfg = tuner.compute_config(
        model,
        sysinfo,
        profile,
        user_ctx=4096,
        runtime_capabilities=caps,
        moe_cache_auto=False,
        moe_cache_mib=1024,
    )
    note = cfg.runtime_capabilities_note or ""
    assert ("PR #33698" in note) is expect_dio


@pytest.mark.parametrize(
    ("os_name", "backend", "build_number", "expect_pin"),
    [
        ("Windows", "cuda", 13042, True),
        ("Windows", "cuda", 13044, True),
        ("Windows", "cuda", 13041, False),
        ("Windows", "hip", 13044, False),
        ("Windows", "vulkan", 13044, False),
        ("Linux", "cuda", 13044, False),
    ],
)
def test_pr33612_windows_cuda_moe_host_expert_pinning_note(
    tmp_path: Path,
    os_name: str,
    backend: str,
    build_number: int,
    expect_pin: bool,
) -> None:
    model = _large_moe_entry(tmp_path, size_gb=48.0)
    sysinfo = _cuda_windows_system(os_name=os_name, backend=backend, free_ram_gb=48.0)
    profile = settings_loader.match_profile(
        "Qwen4-35B-A3B", settings_loader.load_profiles(ROOT / "settings"), "qwen4exp"
    )
    caps = tuner.RuntimeCapabilities(
        probed=True,
        binary_path="llama-server",
        build_number=build_number,
        supports_moe_cache_mib=True,
    )
    cfg = tuner.compute_config(
        model,
        sysinfo,
        profile,
        user_ctx=8192,
        runtime_capabilities=caps,
        moe_cache_auto=False,
        moe_cache_mib=1024,
    )
    note = cfg.runtime_capabilities_note or ""
    assert ("PR #33612" in note) is expect_pin
    if expect_pin:
        assert "28.0 GiB" in note  # 64 / 2 - 4 GiB


def test_yarn_kv_override_and_execution_backend_helpers(tmp_path: Path) -> None:
    assert tuner.normalize_yarn_attn_factor(None) == -1.0
    assert tuner.normalize_yarn_attn_factor("bad") == -1.0
    assert tuner.normalize_yarn_attn_factor(float("nan")) == -1.0
    assert tuner.normalize_yarn_attn_factor(0.0) == -1.0
    assert tuner.normalize_yarn_attn_factor(-2.0) == -1.0
    assert tuner.normalize_yarn_attn_factor(0.01) == pytest.approx(0.1)
    assert tuner.normalize_yarn_attn_factor(99.0) == pytest.approx(10.0)
    assert tuner.normalize_yarn_attn_factor(1.15) == pytest.approx(1.15)

    qwen4 = _qwen4_entry(tmp_path)
    cfg = SimpleNamespace(expert_used_count=12, indexer_top_k=2050)
    args = tuner.model_kv_override_args(qwen4, cfg)  # type: ignore[arg-type]
    assert args == [
        "--override-kv",
        "qwen4exp.expert_used_count=int:12",
        "--override-kv",
        "qwen4exp.attention.indexer.top_k=int:2048",
    ]
    deduped = tuner.model_kv_override_args(
        qwen4,
        cfg,  # type: ignore[arg-type]
        existing_keys={"qwen4exp.expert_used_count"},
    )
    assert deduped == [
        "--override-kv",
        "qwen4exp.attention.indexer.top_k=int:2048",
    ]

    # hy-v4-flash kpool_select_tail enforces minimum = 2 * kpool.
    assert tuner.align_indexer_top_k(2, kpool=4, minimum=8) == 8
    assert tuner.align_indexer_top_k(2050, kpool=4) == 2048
    assert tuner.align_indexer_top_k(2051, kpool=4) == 2052
    assert tuner.align_indexer_top_k(100, kpool=4, maximum=64) == 64

    sys_rocm = _cuda_windows_system(backend="rocm")
    assert tuner.detect_execution_backend(sys_rocm, 10) == "hip"
    assert tuner.detect_execution_backend(sys_rocm, 0) == "cpu"
    sys_unknown = _cuda_windows_system(backend="")
    assert tuner.detect_execution_backend(sys_unknown, 10) == "unknown"


def test_control_api_settings_shorthands_force_restart_and_errors() -> None:
    store = {"ctx": 65536, "expert_used_count": 8}
    calls: list = []

    def switch_cb(model_id, _timeout_s, opts):
        if model_id == "missing":
            raise ControlApiError("not found", status=404, code="model_not_found")
        calls.append(("switch", model_id, dict(opts)))
        return {"backend_url": "http://127.0.0.1:65531", "alias": model_id}

    def get_cb(model_id, _opts):
        if model_id == "missing":
            raise ControlApiError("not found", status=404, code="model_not_found")
        return {"model_id": model_id or "m1", "values": dict(store)}

    def update_cb(model_id, body):
        calls.append(("update", model_id, dict(body)))
        vals = body.get("values") if isinstance(body.get("values"), dict) else body
        store.update({k: v for k, v in vals.items() if k in store})
        return {"model_id": model_id or "m1", "values": dict(store)}

    def reset_cb(model_id, _body):
        store.update({"ctx": 65536, "expert_used_count": 8})
        return {"model_id": model_id or "m1", "values": dict(store)}

    api = ControlApiServer(
        host="127.0.0.1",
        port=0,
        token="tok-b13044-secret",
        switch_callback=switch_cb,
        get_settings_callback=get_cb,
        update_settings_callback=update_cb,
        reset_settings_callback=reset_cb,
    )
    api.update_models(
        [
            ApiModel(
                id="m1",
                name="Qwen4",
                path="I:/models/qwen4.gguf",
                context_window=1_048_576,
                reasoning=True,
                is_moe=True,
                expert_count=256,
                expert_used_count_default=8,
                expert_used_count_overridable=True,
                indexer_top_k_default=2048,
                indexer_kpool=4,
            )
        ]
    )
    api.start()
    try:
        base = api.base_url
        tok = "tok-b13044-secret"

        # 401 when bearer token is wrong
        st, _, _ = _http_json(base, "GET", "/api/v1/settings", token="wrong-token")
        assert st == 401

        # Shorthand GET / POST / PUT /api/v1/settings & reset
        st, data, _ = _http_json(base, "GET", "/api/v1/settings", token=tok)
        assert st == 200 and data["values"]["ctx"] == 65536

        st, data, _ = _http_json(
            base, "POST", "/api/v1/settings", token=tok, payload={"ctx": 32768}
        )
        assert st == 200 and data["values"]["ctx"] == 32768

        st, data, _ = _http_json(
            base,
            "PUT",
            "/api/v1/models/m1/settings",
            token=tok,
            payload={"expert_used_count": 12},
        )
        assert st == 200 and data["values"]["expert_used_count"] == 12

        st, data, _ = _http_json(
            base, "POST", "/api/v1/settings/reset", token=tok, payload={}
        )
        assert st == 200 and data["values"] == {"ctx": 65536, "expert_used_count": 8}

        # /api/v1/switch with force_restart & overrides alias
        st, _, _ = _http_json(
            base,
            "POST",
            "/api/v1/switch",
            token=tok,
            payload={
                "model_id": "m1",
                "force_restart": True,
                "overrides": {"expert_used_count": 10},
            },
        )
        assert st == 200
        assert calls[-1][0] == "switch"
        assert calls[-1][2].get("force_restart") is True
        assert calls[-1][2].get("settings") == {"expert_used_count": 10}

        # 404 unknown model_id
        st, _, _ = _http_json(base, "GET", "/api/v1/models/missing/settings", token=tok)
        assert st == 404
    finally:
        api.stop()


@pytest.mark.parametrize(
    ("arch", "expect_unusable"),
    [
        ("glm4", True),
        ("bailingmoe2", True),
        ("dots3note", True),
        ("exaone-moe", True),
        ("exaone4", True),
        ("qwen35", False),
        ("qwen35moe", False),
        ("sensenova_loop", False),
        ("raon1nano", False),
    ],
)
def test_skip_only_nextn_archs_disable_embedded_draft_mtp(
    tmp_path: Path, arch: str, expect_unusable: bool
) -> None:
    p = tmp_path / f"sample-{arch}.gguf"
    p.write_bytes(b"GGUF")
    model = ModelEntry(
        path=p,
        name=f"sample-{arch}",
        group="Test",
        size_bytes=1 * 1024**3,
        metadata={
            "general.architecture": arch,
            f"{arch}.block_count": 17,
            f"{arch}.nextn_predict_layers": 1,
            f"{arch}.context_length": 16384,
            f"{arch}.embedding_length": 1536,
            f"{arch}.attention.head_count": 12,
            f"{arch}.attention.head_count_kv": 4,
            f"{arch}.attention.key_length": 128,
            f"{arch}.attention.value_length": 128,
        },
    )
    assert model.has_embedded_mtp is True
    assert tuner.embedded_mtp_draft_unusable(model) is expect_unusable

    profiles = settings_loader.load_profiles(ROOT / "settings")
    profile = settings_loader.match_profile(
        "GLM-OCR-Q8_0" if arch == "glm4" else f"sample-{arch}", profiles, arch
    )
    sysinfo = _cuda_windows_system(backend="vulkan", free_ram_gb=32.0)
    cfg = tuner.compute_config(model, sysinfo, profile, user_ctx=4096)
    cmd = tuner.build_command(
        model,
        cfg,
        profile,
        server_binary="llama-server",
        enable_speculative=True,
        enable_ngram=False,
    )
    assert ("draft-mtp" in cmd) is (not expect_unusable)
    ok, msg, _ = tuner.check_model_build(model, "llama-server")
    assert ok is True
    assert ("invalid unordered_map" in msg) is expect_unusable


def test_dflash_target_layers_out_of_range_and_target_hidden_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tp = tmp_path / "SenseNova-Loop-9B-v2-BF16.gguf"
    tp.write_bytes(b"GGUF")
    target = ModelEntry(
        path=tp,
        name="SenseNova-Loop-9B-v2-BF16",
        group="sensenova",
        size_bytes=16 * 1024**3,
        metadata={
            "general.architecture": "sensenova_loop",
            "sensenova_loop.block_count": 57,
            "sensenova_loop.nextn_predict_layers": 1,
            "sensenova_loop.embedding_length": 4096,
        },
    )
    dp_bad = tmp_path / "SenseNova-Loop-9B-DFlash2-Q8_0.gguf"
    dp_bad.write_bytes(b"GGUF")
    bad_draft = ModelEntry(
        path=dp_bad,
        name="SenseNova-Loop-9B-DFlash2-Q8_0",
        group="sensenova",
        size_bytes=900 * 1024**2,
        metadata={
            "general.architecture": "dflash",
            "dflash.embedding_length": 4096,
            "dflash.conv_kernel_size": 2,
            "dflash.selector_rank": 256,
            "dflash.target_layers": [4, 28, 52, 55, 1000],
        },
    )
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 13044)
    monkeypatch.setattr(tuner, "_probe_binary_version_output", lambda _: "b13044")
    ok, msg, _ = tuner.check_draft_model_build(bad_draft, "llama-server", target=target)
    assert not ok
    assert "[1000]" in msg and "[0, 56]" in msg and "GGML_ASSERT" in msg

    good_draft = ModelEntry(
        path=dp_bad,
        name="SenseNova-Loop-9B-DFlash2-Q8_0",
        group="sensenova",
        size_bytes=900 * 1024**2,
        metadata={
            "general.architecture": "dflash",
            "dflash.embedding_length": 4096,
            "dflash.conv_kernel_size": 2,
            "dflash.selector_rank": 256,
            "dflash.target_layers": [4, 28, 52, 55, 56],
        },
    )
    ok_g, _, _ = tuner.check_draft_model_build(good_draft, "llama-server", target=target)
    assert ok_g

    # Multi-stream dflash.target_hidden_size allowed when binary marker present
    ms_path = tmp_path / "dflash-raon-1-mini-preview-Q8_0.gguf"
    ms_path.write_bytes(b"GGUF")
    ms_draft = ModelEntry(
        path=ms_path,
        name="dflash-raon-1-mini-preview-Q8_0",
        group="KRAFTON",
        size_bytes=700 * 1024**2,
        metadata={
            "general.architecture": "dflash",
            "dflash.embedding_length": 2560,
            "dflash.target_hidden_size": 10240,
            "dflash.conv_kernel_size": 2,
            "dflash.selector_rank": 256,
        },
    )
    monkeypatch.setattr(tuner, "_runtime_has_required_markers", lambda _b, _m: False)
    ok_main, _, _ = tuner.check_draft_model_build(ms_draft, "mainline-server")
    assert not ok_main

    monkeypatch.setattr(
        tuner,
        "_runtime_has_required_markers",
        lambda _b, markers: "dflash 'target_hidden_size' must be positive" in markers,
    )
    ok_fork, _, _ = tuner.check_draft_model_build(ms_draft, "krafton-server")
    assert ok_fork


def test_sensenova_legacy_mhc_keys_rejected_on_canonical_only_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = tmp_path / "SenseNova-Loop-9B-Q8_0.gguf"
    p.write_bytes(b"GGUF")
    v1 = ModelEntry(
        path=p,
        name="SenseNova-Loop-9B-Q8_0",
        group="sensenova",
        size_bytes=9 * 1024**3,
        metadata={
            "general.architecture": "sensenova_loop",
            "sensenova_loop.block_count": 57,
            "sensenova_loop.mhc.start": 4,
        },
    )
    v2 = ModelEntry(
        path=p,
        name="SenseNova-Loop-9B-v2-BF16",
        group="sensenova",
        size_bytes=16 * 1024**3,
        metadata={
            "general.architecture": "sensenova_loop",
            "sensenova_loop.block_count": 57,
            "sensenova_loop.hyper_connection.start": 4,
        },
    )
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 12952)
    monkeypatch.setattr(
        tuner,
        "_runtime_has_required_markers",
        lambda _b, markers: set(markers).issubset(
            {"sensenova_loop", "hyper_connection.start"}
        ),
    )
    ok_v1, msg_v1, _ = tuner.check_model_build(v1, "sn-canonical")
    assert not ok_v1 and "sensenova_loop.mhc.*" in msg_v1 and "b7146929e" in msg_v1
    ok_v2, _, _ = tuner.check_model_build(v2, "sn-canonical")
    assert ok_v2

    # Legacy PR #32588 commit 8056233bc binary still containing mhc.start is allowed
    monkeypatch.setattr(
        tuner,
        "_runtime_has_required_markers",
        lambda _b, markers: set(markers).issubset(
            {"sensenova_loop", "hyper_connection.start", "mhc.start"}
        ),
    )
    ok_legacy, _, _ = tuner.check_model_build(v1, "sn-legacy")
    assert ok_legacy


def test_updated_fork_build_recipe_pins() -> None:
    bdir = ROOT / "building llama.cpp"
    expected = {
        "rocmfpx": ("120141f1f9da0a82bb109135c82cd173107fac25", "b12501"),
        "ternary_bonsai": ("ba8becbe83fc7026ead9775f9f9696b576f64417", "b12303"),
        "turboquant": ("f7c3638e83ff6ee2c8c1ccd7db642dbe2360eccf", "b10943"),
        "sensenova_loop": ("b7146929e8d33336bd647fb71c8a993b0e2a84b2", "sn_"),
        "raon1nano": ("b6626358828007d0140d42399705b73bb7a6444b", "krafton-ai/llama.cpp"),
    }
    for prefix, (sha, token) in expected.items():
        for backend in ("vulkan", "hip"):
            txt = (bdir / f"{prefix}_{backend}_llama_build.ps1").read_text(
                encoding="utf-8"
            )
            assert sha in txt, f"{prefix}_{backend} missing commit {sha}"
            assert token in txt, f"{prefix}_{backend} missing token {token}"
    assert not (bdir / "ocr_vulkan_llama_build.ps1").exists()
    assert not (bdir / "ocr_hip_llama_build.ps1").exists()
    assert not (bdir / "patches" / "rocmfpx-rdna4-mmq-fallback.patch").exists()
    assert (bdir / "patches" / "krafton-raon1nano-hip-compat.patch").is_file()


def test_raon1nano_mtp_rejected_on_pr32200_and_allowed_on_krafton(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = tmp_path / "raon-1-nano-Q8_0_MTP.gguf"
    p.write_bytes(b"GGUF")
    model = ModelEntry(
        path=p,
        name="raon-1-nano-Q8_0_MTP",
        group="KRAFTON",
        size_bytes=3 * 1024**3,
        metadata={
            "general.architecture": "raon1nano",
            "raon1nano.block_count": 25,
            "raon1nano.nextn_predict_layers": 1,
        },
    )
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 12822)
    monkeypatch.setattr(
        tuner,
        "_runtime_has_required_markers",
        lambda _b, markers: markers == ["raon1nano"],
    )
    ok_pr, msg_pr, _ = tuner.check_model_build(model, "pr32200-server")
    assert not ok_pr and "520" in msg_pr and "krafton-ai/llama.cpp" in msg_pr

    monkeypatch.setattr(
        tuner,
        "_runtime_has_required_markers",
        lambda _b, markers: set(markers).issubset(
            {"raon1nano", "raon-1 nano mtp has a single block"}
        ),
    )
    ok_kr, _, _ = tuner.check_model_build(model, "krafton-server")
    assert ok_kr


def test_dflash_custom_decoder_arch_laguna_guarded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dp = tmp_path / "laguna-s-2.1-DFlash-Q4_K_M.gguf"
    dp.write_bytes(b"GGUF")
    draft = ModelEntry(
        path=dp,
        name="laguna-s-2.1-DFlash-Q4_K_M",
        group="poolside",
        size_bytes=800 * 1024**2,
        metadata={
            "general.architecture": "dflash",
            "dflash.decoder_arch": "laguna",
            "dflash.embedding_length": 3072,
            "dflash.block_count": 6,
            "dflash.block_size": 16,
            "dflash.target_layers": [2, 11, 20, 30, 39, 48],
        },
    )
    monkeypatch.setattr(tuner, "probe_binary_build_number", lambda _: 13044)
    monkeypatch.setattr(tuner, "_probe_binary_version_output", lambda _: "b13044")
    monkeypatch.setattr(tuner, "_runtime_has_required_markers", lambda _b, _m: False)
    ok_main, msg_main, _ = tuner.check_draft_model_build(draft, "mainline-server")
    assert not ok_main and "decoder_arch='laguna'" in msg_main

    monkeypatch.setattr(
        tuner,
        "_runtime_has_required_markers",
        lambda _b, markers: "decoder_arch" in markers,
    )
    ok_fork, _, _ = tuner.check_draft_model_build(draft, "laguna-fork")
    assert ok_fork


def _dual_rdna4_system(
    *, backend: str = "Vulkan", free_ram_gb: float = 38.0
) -> SystemInfo:
    is_hip = backend.lower() in {"hip", "rocm"}
    r9700 = GPUInfo(
        index=0,
        name="AMD Radeon AI PRO R9700",
        vendor="amd",
        total_vram_mb=32640,
        free_vram_mb=32460 if is_hip else 31744,
        hip_index=0 if is_hip else 1,
        runtime_backend="ROCm" if is_hip else "Vulkan",
        runtime_device="ROCm0" if is_hip else "Vulkan1",
    )
    rx9070 = GPUInfo(
        index=1,
        name="AMD Radeon RX 9070 XT",
        vendor="amd",
        total_vram_mb=16304,
        free_vram_mb=16180 if is_hip else 15462,
        hip_index=1 if is_hip else 0,
        runtime_backend="ROCm" if is_hip else "Vulkan",
        runtime_device="ROCm1" if is_hip else "Vulkan0",
    )
    return SystemInfo(
        os_name="Windows",
        cpu_name="Intel Core Ultra 9 285K",
        cpu_cores_physical=24,
        cpu_cores_logical=24,
        total_ram_gb=47.4,
        free_ram_gb=free_ram_gb,
        gpus=[r9700, rx9070],
    )


def _qwen4exp_ple_entry(
    tmp_path: Path,
    *,
    name: str,
    resident_gb: float,
    ple_gb: float,
    mmproj_gb: float,
    n_layers: int = 40,
    native_ctx: int = 1_048_576,
    qwen4_pre: bool = True,
) -> ModelEntry:
    total_bytes = int((resident_gb + ple_gb) * 1024**3)
    ple_bytes = int(ple_gb * 1024**3)
    mp = tmp_path / f"{name}.gguf"
    mp.write_bytes(b"GGUF")
    mm = tmp_path / f"mmproj-{name}.gguf"
    mm.write_bytes(b"\x00" * 1024)
    entry = ModelEntry(
        path=mp,
        name=name,
        group="Alibaba",
        size_bytes=total_bytes,
        mmproj=mm,
        metadata={
            "general.architecture": "qwen4exp",
            "tokenizer.ggml.pre": "qwen4" if qwen4_pre else "qwen2",
            "qwen4exp.block_count": n_layers,
            "qwen4exp.context_length": native_ctx,
            "qwen4exp.embedding_length": 2048,
            "qwen4exp.attention.head_count": 16,
            "qwen4exp.attention.head_count_kv": 2,
            "qwen4exp.attention.key_length": 256,
            "qwen4exp.attention.value_length": 256,
            "qwen4exp.attention.compress_ratios": [1, 4],
            "qwen4exp.attention.indexer.key_length": 64,
            "qwen4exp.attention.indexer.top_k": 2048,
            "qwen4exp.expert_count": 256,
            "qwen4exp.expert_used_count": 8,
            "qwen4exp.full_attention_interval": 4,
            "qwen4exp.ssm.conv_kernel": 4,
            "qwen4exp.ssm.state_size": 128,
            "qwen4exp.ssm.group_count": 16,
            "qwen4exp.ssm.time_step_rank": 32,
            "qwen4exp.ssm.inner_size": 4096,
            "qwen4exp.nextn_predict_layers": 1 if qwen4_pre else 0,
            "__mtp_scan__": "found" if qwen4_pre else "absent",
            "__read_lazy_tensor_bytes__": ple_bytes,
        },
    )
    # Patch mmproj stat size via a dedicated sparse/seekable file? No: use a tiny
    # helper subclass or monkeypatch in test; here we write exact sparse file on
    # NTFS? Better: tests monkeypatch Path.stat or use os.truncate when small.
    entry.metadata["__test_mmproj_gb__"] = mmproj_gb
    return entry


def test_qwen4exp_b12977_calibrated_buffers_and_legacy_fallback() -> None:
    # Legacy / unprobed builds keep the conservative b10666 5.5 GiB + 215 B/(ctx*ub)
    # host runtime formula and 72 B/(ctx*ub) Vulkan compute formula.
    fixed_old, dyn_old = tuner._qwen4exp_host_runtime_gb(131072, 256, 1, build_number=None)
    assert fixed_old == pytest.approx(5.5)
    assert dyn_old > 6.0

    fixed_new, dyn_new = tuner._qwen4exp_host_runtime_gb(131072, 512, 1, build_number=13044)
    assert fixed_new == pytest.approx(2.0)
    assert dyn_new < 0.6

    vk_old = tuner._qwen4exp_device_compute_gb(
        131072, 512, 1, gpu_count=2, is_hip=False, cache_k="q8_0", cache_v="q8_0", build_number=10666
    )[0]
    vk_new = tuner._qwen4exp_device_compute_gb(
        131072, 512, 1, gpu_count=2, is_hip=False, cache_k="q8_0", cache_v="q8_0", build_number=13044
    )[0]
    assert vk_new < vk_old * 0.5


def test_qwen4exp_v575_auto_ple_resident_vulkan_vs_hip_and_throughput_peer_mmproj(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import performance_target as pt

    qwen4 = _qwen4exp_ple_entry(
        tmp_path,
        name="Qwen4-35B-A3B-UD-Q6_K_XL",
        resident_gb=28.36,
        ple_gb=20.27,
        mmproj_gb=1.66,
        n_layers=40,
        native_ctx=1_048_576,
        qwen4_pre=True,
    )
    real_stat = Path.stat

    def _fake_stat(self: Path, *args, **kwargs):
        st = real_stat(self, *args, **kwargs)
        if self == qwen4.mmproj:
            return SimpleNamespace(st_size=int(1.66 * 1024**3), st_mtime_ns=st.st_mtime_ns)
        return st

    monkeypatch.setattr(Path, "stat", _fake_stat)
    profs = settings_loader.load_profiles(ROOT / "settings")
    prof = settings_loader.match_profile(qwen4.name, profs, "qwen4exp")
    caps = tuner.RuntimeCapabilities(probed=True, binary_path="llama-server", build_number=13044)
    prios = {"R9700": 10, "9070": 5}

    # 1. Vulkan Balanced: 131k Q8_0 sweet spot, ub=512, resident PLE in DDR5 RAM
    vk_sys = _dual_rdna4_system(backend="Vulkan", free_ram_gb=36.0)
    cfg_vk_bal = tuner.compute_config(
        qwen4,
        vk_sys,
        prof,
        gpu_priorities=prios,
        perf_target=pt.get_target("balanced"),
        runtime_capabilities=caps,
    )
    assert cfg_vk_bal.ctx == 131072
    assert cfg_vk_bal.ubatch == 512
    assert cfg_vk_bal.batch == 2048
    assert cfg_vk_bal.cache_k == "q8_0" and cfg_vk_bal.cache_v == "q8_0"
    assert cfg_vk_bal.ple_resident_in_ram is True
    assert cfg_vk_bal.load_mode == "none"
    assert cfg_vk_bal.mapped_model_ram_gb == 0.0
    cmd_vk = tuner.build_command(qwen4, cfg_vk_bal, prof)
    assert "--lazy-mode" in cmd_vk and cmd_vk[cmd_vk.index("--lazy-mode") + 1] == "off"
    assert "-ot" in cmd_vk and "per_layer_token_embd=CPU" in cmd_vk

    # 2. Vulkan Balanced with tight RAM (22 GiB): must NOT force resident PLE
    vk_tight = _dual_rdna4_system(backend="Vulkan", free_ram_gb=22.0)
    cfg_vk_tight = tuner.compute_config(
        qwen4,
        vk_tight,
        prof,
        gpu_priorities=prios,
        perf_target=pt.get_target("balanced"),
        runtime_capabilities=caps,
    )
    assert cfg_vk_tight.ple_resident_in_ram is False
    cmd_tight = tuner.build_command(qwen4, cfg_vk_tight, prof)
    assert cmd_tight[cmd_tight.index("--lazy-mode") + 1] == "on"

    # 3. Vulkan Throughput: single-GPU R9700 (0.000,1.000) + peer mmproj on Vulkan0
    cfg_vk_tp = tuner.compute_config(
        qwen4,
        vk_sys,
        prof,
        gpu_priorities=prios,
        perf_target=pt.get_target("throughput"),
        runtime_capabilities=caps,
    )
    assert cfg_vk_tp.tensor_split == "0.000,1.000"
    assert cfg_vk_tp.main_gpu == 1
    assert cfg_vk_tp.mmproj_device == "Vulkan0"
    assert "GGML_VK_VISIBLE_DEVICES" not in cfg_vk_tp.env_overrides
    assert cfg_vk_tp.ple_resident_in_ram is True

    # 4. HIP Balanced: NEVER enables resident PLE (--load-mode none crashes dual-GPU HIP)
    hip_sys = _dual_rdna4_system(backend="ROCm", free_ram_gb=36.0)
    cfg_hip_bal = tuner.compute_config(
        qwen4,
        hip_sys,
        prof,
        gpu_priorities=prios,
        perf_target=pt.get_target("balanced"),
        runtime_capabilities=caps,
    )
    assert cfg_hip_bal.ple_resident_in_ram is False
    assert cfg_hip_bal.ctx == 131072
    assert cfg_hip_bal.ubatch == 512

    # 5. Explicit user_ctx=1M still spans dual-GPU up to ~900k+ at ub=64
    cfg_1m = tuner.compute_config(
        qwen4,
        vk_sys,
        prof,
        user_ctx=1_048_576,
        gpu_priorities=prios,
        perf_target=pt.get_target("balanced"),
        runtime_capabilities=caps,
    )
    assert cfg_1m.ctx > 800_000
    assert cfg_1m.ubatch == 64


def test_qwen38_iq3xxs_auto_no_mmproj_offload_and_full_gpu_promotion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import performance_target as pt

    q38 = _qwen4exp_ple_entry(
        tmp_path,
        name="Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS",
        resident_gb=43.81,
        ple_gb=26.82,
        mmproj_gb=0.85,
        n_layers=48,
        native_ctx=262_144,
        qwen4_pre=False,
    )
    real_stat = Path.stat

    def _fake_stat(self: Path, *args, **kwargs):
        st = real_stat(self, *args, **kwargs)
        if self == q38.mmproj:
            return SimpleNamespace(st_size=int(0.85 * 1024**3), st_mtime_ns=st.st_mtime_ns)
        return st

    monkeypatch.setattr(Path, "stat", _fake_stat)
    profs = settings_loader.load_profiles(ROOT / "settings")
    prof = settings_loader.match_profile(q38.name, profs, "qwen4exp")
    caps = tuner.RuntimeCapabilities(probed=True, binary_path="llama-server", build_number=13044)
    prios = {"R9700": 10, "9070": 5}

    # Vulkan Balanced: moves mmproj to CPU and eliminates last CPU MoE layers -> full GPU!
    vk_sys = _dual_rdna4_system(backend="Vulkan", free_ram_gb=34.0)
    cfg_vk = tuner.compute_config(
        q38,
        vk_sys,
        prof,
        gpu_priorities=prios,
        perf_target=pt.get_target("balanced"),
        runtime_capabilities=caps,
    )
    assert cfg_vk.no_mmproj_offload is True
    assert cfg_vk.n_cpu_moe is None
    assert cfg_vk.full_offload is True
    assert cfg_vk.ctx >= 32768
    assert cfg_vk.tensor_split == "15.000,33.000"

    # HIP Balanced: balanced 32/16 split so 16 GB ROCm1 never spills to WDDM RAM
    hip_sys = _dual_rdna4_system(backend="ROCm", free_ram_gb=34.0)
    cfg_hip = tuner.compute_config(
        q38,
        hip_sys,
        prof,
        gpu_priorities=prios,
        perf_target=pt.get_target("balanced"),
        runtime_capabilities=caps,
    )
    assert cfg_hip.no_mmproj_offload is True
    assert cfg_hip.n_cpu_moe is None
    assert cfg_hip.full_offload is True
    assert cfg_hip.ple_resident_in_ram is False
    parts = [int(float(x)) for x in (cfg_hip.tensor_split or "0,0").split(",")]
    assert parts[0] >= 32 and parts[1] <= 16

    # Safe preset keeps desktop headroom (does not promote tight full-GPU)
    cfg_safe = tuner.compute_config(
        q38,
        vk_sys,
        prof,
        gpu_priorities=prios,
        perf_target=pt.get_target("safe"),
        runtime_capabilities=caps,
    )
    assert cfg_safe.no_mmproj_offload is True
    assert cfg_safe.n_cpu_moe is not None and cfg_safe.n_cpu_moe > 0
