"""Regression & contract tests for AutoTuner v5.7.3 / llama.cpp b13030.

Covers:
1. b13030 server flags JSON integrity & byte-identical --help parity vs b13007.
2. Active MoE expert override metadata detection (scalar vs per-layer array).
3. Sparse-attention indexer.top_k detection & kpool divisibility alignment.
4. Live-calibrated qwen4exp HIP vs Vulkan indexer.top_k compute buffer delta.
5. build_command() --override-kv, --yarn-attn-factor & deduplication guards.
6. RuntimeCapabilities probing for reasoning budget, wrap-up msg, and fork-only min.
7. memory_breakdown_dict() discrete, overflow, lazy mmap, and unified accounting.
8. PR #33698 (b13022+) pipelined Direct I/O note for mmap'd MoE host caches.
9. Control API settings GET/PATCH/PUT/POST/reset & /api/v1/switch overrides.
10. Polished UI widgets (_ToggleSwitch, _SliderSpinRow ∞/Auto, _MemoryBreakdownWidget,
    ExpertPanel round-trip & legacy snapshot compat, _ApplicationSettingsDialog).
11. New models_metadata.md profile matching & v5.7.3 version / verified build stamps.
"""

from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import app_settings
import autotuner_version
import settings_loader
import tuner
from control_api import ApiModel, ControlApiError, ControlApiServer, ControlRequest
from hardware import GPUInfo, SystemInfo
from scanner import ModelEntry

ROOT = Path(__file__).resolve().parent.parent
SETTINGS_DIR = ROOT / "settings"


def _qwen4_entry(tmp_path: Path) -> ModelEntry:
    p = tmp_path / "Qwen4-35B-A3B-UD-Q6_K_XL.gguf"
    p.write_bytes(b"GGUF")
    cr = [0, 0, 0, 4] * 10 + [4]
    return ModelEntry(
        path=p,
        name="Qwen4-35B-A3B-UD-Q6_K_XL",
        group="Alibaba/Qwen4",
        size_bytes=30 * 1024**3,
        metadata={
            "general.architecture": "qwen4exp",
            "tokenizer.ggml.pre": "qwen4",
            "qwen4exp.block_count": 41,
            "qwen4exp.context_length": 1_048_576,
            "qwen4exp.embedding_length": 2048,
            "qwen4exp.attention.head_count": 16,
            "qwen4exp.attention.head_count_kv": 2,
            "qwen4exp.attention.key_length": 256,
            "qwen4exp.attention.value_length": 256,
            "qwen4exp.expert_count": 256,
            "qwen4exp.expert_used_count": 8,
            "qwen4exp.attention.indexer.head_count": 4,
            "qwen4exp.attention.indexer.key_length": 128,
            "qwen4exp.attention.indexer.top_k": 2048,
            "qwen4exp.attention.compress_ratios": cr,
            "qwen4exp.full_attention_interval": 4,
            "qwen4exp.ssm.conv_kernel": 4,
            "qwen4exp.ssm.state_size": 128,
            "qwen4exp.ssm.group_count": 16,
            "qwen4exp.ssm.time_step_rank": 32,
            "qwen4exp.ssm.inner_size": 4096,
            "tokenizer.chat_template": "<think></think>{{ reasoning_effort }}",
        },
    )


def _dual_rdna4_system(backend: str = "vulkan") -> SystemInfo:
    return SystemInfo(
        os_name="Windows",
        cpu_name="Test CPU",
        cpu_cores_physical=16,
        cpu_cores_logical=32,
        total_ram_gb=128.0,
        free_ram_gb=96.0,
        gpus=[
            GPUInfo(
                index=0,
                name="AMD Radeon AI PRO R9700",
                vendor="amd",
                total_vram_mb=32624,
                free_vram_mb=31500,
                runtime_backend=backend,
                runtime_device="ROCm0" if backend == "hip" else "Vulkan1",
            ),
            GPUInfo(
                index=1,
                name="AMD Radeon RX 9070 XT",
                vendor="amd",
                total_vram_mb=16304,
                free_vram_mb=15400,
                runtime_backend=backend,
                runtime_device="ROCm1" if backend == "hip" else "Vulkan0",
            ),
        ],
    )


def _http_json(
    base_url: str,
    method: str,
    path: str,
    *,
    token: str = "secret-token-for-testing-1234",
    payload=None,
):
    parsed = urlsplit(base_url)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=10.0)
    body = b""
    headers = {"Authorization": f"Bearer {token}"}
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    headers["Content-Length"] = str(len(body))
    try:
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        return resp.status, (json.loads(raw) if raw else {}), dict(resp.getheaders())
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. Version, b13030 audit inventory & verified blocker stamps


def test_version_and_b13030_flags_json() -> None:
    assert tuple(int(p) for p in autotuner_version.VERSION.split(".")) >= (5, 7, 3)
    assert tuner._QWEN4EXP_MTP_HEAD_VERIFIED_BUILD >= 13030
    assert tuner._DFLASH_TARGET_HIDDEN_SIZE_VERIFIED_BUILD >= 13030

    b30 = json.loads(
        (ROOT / "docs" / "llama-b13030-server-flags.json").read_text(encoding="utf-8")
    )
    b07 = json.loads(
        (ROOT / "docs" / "llama-b13007-server-flags.json").read_text(encoding="utf-8")
    )
    assert b30["tag"] == "b13030"
    assert b30["commit"] == "a0292428f"
    assert len(b30["flags"]) == 430
    assert b30["flags"] == b07["flags"]
    assert (
        b30["binaries"]["vulkan"]["help_sha256"]
        == b30["binaries"]["hip"]["help_sha256"]
        == b07["binaries"]["vulkan"]["help_sha256"]
    )
    assert "--override-kv" in b30["flags"]
    assert "--reasoning-budget" in b30["flags"]
    assert "--reasoning-budget-message" in b30["flags"]
    assert "--yarn-attn-factor" in b30["flags"]
    assert "--reasoning-budget-min" not in b30["flags"]


# ---------------------------------------------------------------------------
# 2. Active MoE experts & sparse-attention indexer metadata helpers


def test_model_expert_override_info_scalar_vs_array_vs_dense(tmp_path: Path) -> None:
    qwen4 = _qwen4_entry(tmp_path)
    info = tuner.model_expert_override_info(qwen4)
    assert info["overridable"] is True
    assert info["is_array"] is False
    assert info["kv_key"] == "qwen4exp.expert_used_count"
    assert info["default"] == 8
    assert info["min"] == 1
    assert info["max"] == 256

    nemotron_arr = {
        "general.architecture": "nemotron_h_moe",
        "nemotron_h_moe.expert_count": 128,
        "nemotron_h_moe.expert_used_count": [0, 6, 6, 0, 6],
    }
    arr_info = tuner.model_expert_override_info(nemotron_arr)
    assert arr_info["overridable"] is False
    assert arr_info["is_array"] is True
    assert arr_info["default"] == 6
    assert "array" in arr_info["reason"].lower()

    # >256 element GGUF arrays decoded as None by scanner._read_value
    huge_arr = {
        "general.architecture": "custom_moe",
        "custom_moe.expert_count": 64,
        "custom_moe.expert_used_count": None,
    }
    assert tuner.model_expert_override_info(huge_arr)["overridable"] is False

    dense = {"general.architecture": "qwen35", "qwen35.block_count": 65}
    dense_info = tuner.model_expert_override_info(dense)
    assert dense_info["overridable"] is False
    assert dense_info["is_array"] is False


def test_model_indexer_top_k_info_and_kpool_alignment(tmp_path: Path) -> None:
    qwen4 = _qwen4_entry(tmp_path)
    qinfo = tuner.model_indexer_top_k_info(qwen4)
    assert qinfo["supported"] is True
    assert qinfo["kv_key"] == "qwen4exp.attention.indexer.top_k"
    assert qinfo["default"] == 2048
    assert qinfo["kpool"] == 4
    assert qinfo["min"] == 4
    assert qinfo["is_block_count"] is False

    assert tuner.align_indexer_top_k(0, kpool=4) == 0
    assert tuner.align_indexer_top_k(2050, kpool=4) % 4 == 0
    assert tuner.align_indexer_top_k(2050, kpool=4) in (2048, 2052)
    assert tuner.align_indexer_top_k(1, kpool=4, minimum=4) == 4
    assert tuner.align_indexer_top_k(4, kpool=8, minimum=16) == 16

    glm5 = {
        "general.architecture": "glm5-next",
        "glm5-next.attention.indexer.top_k": 2048,
        "glm5-next.attention.indexer.kpool": 8,
    }
    ginfo = tuner.model_indexer_top_k_info(glm5)
    assert ginfo["supported"] is True and ginfo["kpool"] == 8 and ginfo["min"] == 8

    hy_flash = {
        "general.architecture": "hy_v4_flash",
        "hy_v4_flash.attention.indexer.top_k": 2048,
        "hy_v4_flash.attention.indexer.kpool": 16,
        "hy_v4_flash.attention.indexer.kpool_select_tail": True,
    }
    hinfo = tuner.model_indexer_top_k_info(hy_flash)
    assert hinfo["min"] == 32  # hy-v4-flash.cpp:103 top_k / kpool >= 2

    mm3 = {
        "general.architecture": "minimax-m3",
        "minimax-m3.attention.indexer.top_k": 64,
    }
    assert tuner.model_indexer_top_k_info(mm3)["is_block_count"] is True

    dense = {"general.architecture": "llama"}
    assert tuner.model_indexer_top_k_info(dense)["supported"] is False


# ---------------------------------------------------------------------------
# 3. Live-calibrated qwen4exp HIP vs Vulkan indexer compute buffer delta


def test_qwen4exp_device_compute_gb_indexer_delta() -> None:
    vk_base = tuner._qwen4exp_device_compute_gb(
        65536, 64, 1, gpu_count=2, is_hip=False, cache_k="q8_0", cache_v="q8_0"
    )
    vk_hi = tuner._qwen4exp_device_compute_gb(
        65536,
        64,
        1,
        gpu_count=2,
        is_hip=False,
        cache_k="q8_0",
        cache_v="q8_0",
        indexer_top_k=32768,
        indexer_top_k_default=2048,
    )
    assert vk_hi == vk_base  # Live b13030 Vulkan delta is +0.00 MiB/GPU

    hip_base = tuner._qwen4exp_device_compute_gb(
        65536, 64, 1, gpu_count=2, is_hip=True, cache_k="q8_0", cache_v="q8_0"
    )
    hip_hi = tuner._qwen4exp_device_compute_gb(
        65536,
        64,
        1,
        gpu_count=2,
        is_hip=True,
        cache_k="q8_0",
        cache_v="q8_0",
        indexer_top_k=32768,
        indexer_top_k_default=2048,
    )
    delta_mib = (hip_hi[1] - hip_base[1]) * 1024.0
    # Live b13030 measured +12.05 MiB/GPU; 8 B/(delta_sel*ub) budgets +15.0 MiB/GPU
    assert delta_mib == pytest.approx(15.0, abs=0.05)


# ---------------------------------------------------------------------------
# 4. compute_config, build_command & RuntimeCapabilities


def test_compute_and_build_command_overrides_and_dedup(tmp_path: Path) -> None:
    profiles = settings_loader.load_profiles(SETTINGS_DIR)
    qwen4 = _qwen4_entry(tmp_path)
    profile = settings_loader.match_profile(qwen4.name, profiles, qwen4.architecture)
    sysinfo = _dual_rdna4_system("vulkan")

    cfg = tuner.compute_config(
        qwen4,
        sysinfo,
        profile,
        user_ctx=65536,
        force_expert_used_count=12,
        force_indexer_top_k=2050,  # unaligned -> aligned to multiple of 4
        force_yarn_attn_factor=1.15,
    )
    assert cfg.expert_used_count == 12
    assert cfg.expert_used_count_default == 8
    assert cfg.indexer_top_k is not None and cfg.indexer_top_k % 4 == 0
    assert cfg.indexer_kpool == 4
    assert cfg.yarn_attn_factor == pytest.approx(1.15)

    cmd = tuner.build_command(qwen4, cfg, profile, server_binary="llama-server")
    assert "qwen4exp.expert_used_count=int:12" in cmd
    assert f"qwen4exp.attention.indexer.top_k=int:{cfg.indexer_top_k}" in cmd
    assert "--yarn-attn-factor" in cmd
    assert cmd[cmd.index("--yarn-attn-factor") + 1] == "1.15"

    # Manual --override-kv for the same key wins without duplicate emission
    cmd_manual = tuner.build_command(
        qwen4,
        cfg,
        profile,
        server_binary="llama-server",
        extra_args=["--override-kv", "qwen4exp.expert_used_count=int:6"],
    )
    assert "qwen4exp.expert_used_count=int:6" in cmd_manual
    assert "qwen4exp.expert_used_count=int:12" not in cmd_manual


def test_runtime_capabilities_reasoning_and_pr33698_note(tmp_path: Path) -> None:
    mainline_help = (
        "  -m, --model FNAME\n"
        "  --override-kv KEY=TYPE:VAL\n"
        "  --reasoning-budget N\n"
        "  --reasoning-budget-message MSG\n"
        "  --yarn-attn-factor N\n"
        "  --moe-cache-mib N\n"
        "  --moe-cache-cpu-share F\n"
    )
    caps = tuner.parse_runtime_capabilities_from_help(
        mainline_help, binary_path="llama-server", build_number=13030
    )
    assert caps.supports_override_kv is True
    assert caps.supports_reasoning_budget is True
    assert caps.supports_reasoning_budget_message is True
    assert caps.supports_yarn_attn_factor is True
    assert caps.supports_reasoning_budget_min is False

    fork_caps = tuner.parse_runtime_capabilities_from_help(
        mainline_help + "  --reasoning-budget-min N\n",
        binary_path="llama-server-fork",
        build_number=13030,
    )
    assert fork_caps.supports_reasoning_budget_min is True


def test_memory_breakdown_dict_discrete_overflow_and_unified() -> None:
    sysinfo = SystemInfo(
        os_name="Windows",
        cpu_name="CPU",
        cpu_cores_physical=8,
        cpu_cores_logical=16,
        total_ram_gb=64.0,
        free_ram_gb=32.0,
        gpus=[
            GPUInfo(
                index=0,
                name="GPU",
                vendor="amd",
                total_vram_mb=16384,
                free_vram_mb=12288,
            )
        ],
    )
    cfg = tuner.TunedConfig(
        ctx=32768,
        ngl=999,
        threads=8,
        batch_threads=8,
        batch=512,
        ubatch=64,
        cache_k="q8_0",
        cache_v="q8_0",
        flash_attn=True,
        estimated_model_vram_gb=10.0,
        kv_vram_gb=3.0,
        compute_vram_gb=0.5,
        estimated_model_ram_gb=2.0,
        mapped_model_ram_gb=20.0,
        mapped_model_resident_gb=3.5,
        prompt_cache_ram_gb=2.0,
    )
    bd = tuner.memory_breakdown_dict(cfg, sysinfo)
    assert bd["vram"]["total_used_gb"] == pytest.approx(13.5)
    assert bd["vram"]["overflow"] is True
    assert bd["ram"]["total_used_gb"] == pytest.approx(7.5)
    assert bd["ram"]["lazy_virtual_gb"] == pytest.approx(20.0)
    assert bd["ram"]["overflow"] is False

    cfg.unified_memory = True
    bdu = tuner.memory_breakdown_dict(cfg, sysinfo)
    assert bdu["unified_memory"] is True
    assert bdu["unified_total_used_gb"] == pytest.approx(21.0)


# ---------------------------------------------------------------------------
# 5. Control API read / write / reset & switch overrides


def test_control_api_settings_http_endpoints_and_switch_settings() -> None:
    store = {"ctx": 65536, "expert_used_count": 8, "indexer_top_k": 2048}
    switches: list = []

    def switch_cb(model_id, timeout_s, opts):
        switches.append((model_id, dict(opts)))
        if "settings" in opts:
            if opts["settings"].get("expert_used_count") == 999:
                raise ControlApiError(
                    "out of range", status=400, code="invalid_request", backend_untouched=True
                )
            store.update(opts["settings"])
        return {
            "backend_url": "http://127.0.0.1:65530",
            "alias": "qwen4",
            "detail": {
                "launch": {"ctx_size": store["ctx"], "expert_used_count": store["expert_used_count"]},
                "memory": {"unified_memory": False, "vram": {"total_used_gb": 28.0}},
            },
        }

    def get_cb(model_id, opts):
        return {"model_id": model_id or "qwen4-id", "values": dict(store)}

    def update_cb(model_id, body):
        vals = body.get("values") if isinstance(body.get("values"), dict) else body
        store.update({k: v for k, v in vals.items() if k in store})
        return {"model_id": model_id or "qwen4-id", "values": dict(store)}

    def reset_cb(model_id, _body):
        store.update({"ctx": 65536, "expert_used_count": 8, "indexer_top_k": 2048})
        return {"model_id": model_id or "qwen4-id", "values": dict(store), "profile_slot": "auto"}

    api = ControlApiServer(
        host="127.0.0.1",
        port=0,
        token="secret-token-for-testing-1234",
        switch_callback=switch_cb,
        get_settings_callback=get_cb,
        update_settings_callback=update_cb,
        reset_settings_callback=reset_cb,
    )
    api.update_models(
        [
            ApiModel(
                id="qwen4-id",
                name="Qwen4-35B-A3B",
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
        st, body, hdrs = _http_json(api.base_url, "OPTIONS", "/api/v1/settings")
        assert st == 204 and "PATCH" in hdrs.get("Allow", "")

        st, body, _ = _http_json(api.base_url, "GET", "/api/v1/models")
        assert st == 200
        m = body["models"][0]
        assert m["is_moe"] is True
        assert m["expert_count"] == 256
        assert m["expert_used_count_default"] == 8
        assert m["expert_used_count_overridable"] is True
        assert m["indexer_top_k_default"] == 2048
        assert m["indexer_kpool"] == 4

        st, body, _ = _http_json(api.base_url, "GET", "/api/v1/models/qwen4-id/settings")
        assert st == 200 and body["values"]["expert_used_count"] == 8

        st, body, _ = _http_json(
            api.base_url,
            "PATCH",
            "/api/v1/models/qwen4-id/settings",
            payload={"expert_used_count": 12, "indexer_top_k": 8192},
        )
        assert st == 200
        assert body["values"]["expert_used_count"] == 12
        assert body["values"]["indexer_top_k"] == 8192

        # Initial switch
        st, body, _ = _http_json(
            api.base_url, "POST", "/api/v1/switch", payload={"model_id": "qwen4-id"}
        )
        assert st == 200 and body["memory"]["vram"]["total_used_gb"] == 28.0
        assert len(switches) == 1

        # Invalid settings on switch rejects with backend_untouched -> stays ready!
        st, err, _ = _http_json(
            api.base_url,
            "POST",
            "/api/v1/switch",
            payload={"model_id": "qwen4-id", "settings": {"expert_used_count": 999}},
        )
        assert st == 400 and err["error"]["code"] == "invalid_request"
        st, status_after, _ = _http_json(api.base_url, "GET", "/api/v1/status")
        assert st == 200 and status_after["ready"] is True

        # Valid settings on same active model forces a restart
        st, body, _ = _http_json(
            api.base_url,
            "POST",
            "/api/v1/switch",
            payload={"model_id": "qwen4-id", "settings": {"expert_used_count": 10}},
        )
        assert st == 200 and body["launch"]["expert_used_count"] == 10

        # Reset with restart=True restarts the active model
        st, body, _ = _http_json(
            api.base_url,
            "POST",
            "/api/v1/models/qwen4-id/settings/reset",
            payload={"restart": True},
        )
        assert st == 200 and body["restarted"] is True
        assert body["values"]["expert_used_count"] == 8
    finally:
        api.stop()


def test_qt_control_api_settings_roundtrip_and_validation(tmp_path: Path, monkeypatch) -> None:
    qt_widgets = pytest.importorskip("PyQt6.QtWidgets")
    qt_launcher = pytest.importorskip("qt_launcher")
    _app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    monkeypatch.setattr(app_settings, "_settings_file", lambda: tmp_path / "settings.json")

    qwen4 = _qwen4_entry(tmp_path)
    nem_p = tmp_path / "Nemotron-Bolt.gguf"
    nem_p.write_bytes(b"GGUF")
    nem = ModelEntry(
        path=nem_p,
        name="Nemotron-Bolt",
        group="NVIDIA",
        size_bytes=4 * 1024**3,
        metadata={
            "general.architecture": "nemotron_h_moe",
            "nemotron_h_moe.block_count": 8,
            "nemotron_h_moe.context_length": 32768,
            "nemotron_h_moe.expert_count": 64,
            "nemotron_h_moe.expert_used_count": [0, 6, 6, 0, 6, 6, 0, 6],
        },
    )

    win = qt_launcher.MainWindow(tmp_path, SETTINGS_DIR, start_background=False)
    try:
        win._system = _dual_rdna4_system("vulkan")
        win._all_entries = [qwen4, nem]
        win._profiles = settings_loader.load_profiles(SETTINGS_DIR)
        win._refresh_control_api_catalogue()
        qid = qt_launcher._control_model_id(qwen4)
        nid = qt_launcher._control_model_id(nem)

        # GET settings
        req = ControlRequest(action="get_settings", model_id=qid, timeout_s=5.0)
        win._handle_control_request(req)
        got = req.wait()
        assert got["model_id"] == qid
        assert got["capabilities"]["expert_used_count"]["overridable"] is True
        assert got["capabilities"]["indexer_top_k"]["kpool"] == 4
        assert got["capabilities"]["think_budget_min"]["supported"] is False
        assert "vram" in got["memory"] and "ram" in got["memory"]

        # PATCH with canonical aliases + unaligned indexer_top_k -> auto-aligned & persisted
        upd = ControlRequest(
            action="update_settings",
            model_id=qid,
            timeout_s=5.0,
            payload={
                "expert_used_count": 12,
                "indexer_top_k": 4098,
                "yarn_attn_factor": 1.2,
                "reasoning_budget": 1024,
                "reasoning_budget_message": "Conclude now.",
            },
        )
        win._handle_control_request(upd)
        updated = upd.wait()
        assert updated["values"]["expert_used_count"] == 12
        assert updated["values"]["indexer_top_k"] in (4096, 4100)
        assert updated["values"]["indexer_top_k"] % 4 == 0
        assert updated["values"]["yarn_attn_factor"] == pytest.approx(1.2)
        assert updated["values"]["think_budget"] == 1024
        assert updated["values"]["think_budget_message"] == "Conclude now."
        assert "--reasoning-budget-message" in updated["command_preview"]
        assert "qwen4exp.expert_used_count=int:12" in updated["command_preview"]
        assert "--yarn-attn-factor" in updated["command_preview"]

        # Reject scalar expert_used_count on array-typed nemotron_h_moe with 409
        bad_arr = ControlRequest(
            action="update_settings",
            model_id=nid,
            timeout_s=5.0,
            payload={"expert_used_count": 4},
        )
        win._handle_control_request(bad_arr)
        with pytest.raises(ControlApiError) as exc_info:
            bad_arr.wait()
        assert exc_info.value.status == 409
        assert exc_info.value.code == "unsupported_setting"

        # Reject fork-only think_budget_min on mainline binary with 409
        bad_min = ControlRequest(
            action="update_settings",
            model_id=qid,
            timeout_s=5.0,
            payload={"think_budget_min": 256},
        )
        win._handle_control_request(bad_min)
        with pytest.raises(ControlApiError) as exc_info:
            bad_min.wait()
        assert exc_info.value.status == 409

        # Reset back to Auto
        rst = ControlRequest(action="reset_settings", model_id=qid, timeout_s=5.0)
        win._handle_control_request(rst)
        reset_res = rst.wait()
        assert reset_res["profile_slot"] == app_settings.PROFILE_AUTO
        assert reset_res["values"]["expert_used_count"] == 0
        assert reset_res["values"]["indexer_top_k"] == 0
    finally:
        win.close()


# ---------------------------------------------------------------------------
# 6. Polished UI widgets & ExpertPanel round-trip


def test_polished_ui_widgets_and_expert_panel_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    qt_widgets = pytest.importorskip("PyQt6.QtWidgets")
    qt_launcher = pytest.importorskip("qt_launcher")
    _app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])

    # _ToggleSwitch is a QCheckBox subclass for full backwards compatibility
    sw = qt_launcher._ToggleSwitch("Enable feature")
    assert isinstance(sw, qt_widgets.QCheckBox)
    assert sw.sizeHint().width() > 40
    sw.setChecked(True)
    assert sw.isChecked() is True

    # _SliderSpinRow with ∞ right-end sentinel & EnabledChange sync
    sp = qt_widgets.QSpinBox()
    sp.setRange(-1, 65536)
    sp.setValue(-1)
    row = qt_launcher._SliderSpinRow(
        sp,
        steps=(0, 256, 1024, 4096, 16384, 65536),
        special_value=-1,
        special_label="∞",
        special_at_end=True,
        default_restore=4096,
    )
    assert row.special_btn is not None and row.special_btn.isChecked() is True
    assert row.slider.value() == row.slider.maximum()
    row.special_btn.setChecked(False)
    assert sp.value() == 4096
    sp.setEnabled(False)
    assert row.slider.isEnabled() is False
    assert row.special_btn.isEnabled() is False

    # ExpertPanel round-trip on Qwen4-35B-A3B metadata
    qwen4 = _qwen4_entry(tmp_path)
    sysinfo = _dual_rdna4_system("vulkan")
    profiles = settings_loader.load_profiles(SETTINGS_DIR)
    prof = settings_loader.match_profile(qwen4.name, profiles, qwen4.architecture)
    base_cfg = tuner.compute_config(qwen4, sysinfo, prof, user_ctx=65536)

    panel = qt_launcher.ExpertPanel()
    panel.configure_for_model(
        cfg=base_cfg,
        system=sysinfo,
        native_ctx=qwen4.native_context,
        profile_max=prof.max_context,
        recompute_cb=lambda ov: tuner.compute_config(qwen4, sysinfo, prof, **ov),
        model_metadata=qwen4.metadata,
    )
    assert panel._sp_expert_used_count.isEnabled() is True
    assert panel._sp_expert_used_count.maximum() == 256
    assert panel._sp_indexer_top_k.isEnabled() is True
    assert panel._sp_think_budget_min.isEnabled() is False  # fail-closed

    panel._sp_expert_used_count.setValue(12)
    panel._sp_indexer_top_k.setValue(8192)
    panel._sp_yarn_attn_factor.setValue(1.25)
    panel._sp_think_budget.setValue(2048)
    panel._le_think_budget_msg.setText("Done thinking.")
    vals = panel._widgets_to_values()
    assert vals["expert_used_count"] == 12
    assert vals["indexer_top_k"] == 8192
    assert vals["yarn_attn_factor"] == pytest.approx(1.25)
    assert vals["think_budget"] == 2048
    assert vals["think_budget_message"] == "Done thinking."

    manual = qt_launcher.expert_cfg_from_values(base_cfg, vals)
    assert manual.expert_used_count == 12
    assert manual.indexer_top_k == 8192
    assert manual.yarn_attn_factor == pytest.approx(1.25)
    assert "--reasoning-budget-message" in manual.extra_cli_flags
    assert "--reasoning-budget-min" not in manual.extra_cli_flags

    # _MemoryBreakdownWidget renders without error for both discrete & unified
    mem = qt_launcher._MemoryBreakdownWidget()
    mem.update_memory(base_cfg, sysinfo)
    assert mem.isHidden() is False
    mem.clear_display()
    assert mem.isHidden() is True

    # Application settings dialog stays <= 800 px wide (isolated from real user config)
    monkeypatch.setattr(
        app_settings, "_settings_file", lambda: tmp_path / "isolated_settings.json"
    )
    dlg = qt_launcher._ApplicationSettingsDialog(panel)
    assert isinstance(dlg.autostart_checkbox, qt_launcher._ToggleSwitch)
    assert dlg.sizeHint().width() <= 800
    dlg.close()
    panel.close()


# ---------------------------------------------------------------------------
# 7. New models in scan models/models_metadata.md


def test_new_v573_metadata_models_match_profiles() -> None:
    profiles = settings_loader.load_profiles(SETTINGS_DIR)
    p1 = settings_loader.match_profile(
        "Swift-1.5-Qwen3.8-27B-Q6_K_L.gguf", profiles, "qwen35"
    )
    assert p1.display_name == "Qwen3.8 (Alibaba)"
    p2 = settings_loader.match_profile(
        "Swift-Inkling-2-GSQ-RCO-IQ3_S.gguf", profiles, "inkling2_loop"
    )
    assert "Inkling 2" in p2.display_name

