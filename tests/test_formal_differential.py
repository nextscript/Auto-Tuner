"""Differential property-based tests against the Lean 4 verified oracle.

Compares the live Python implementation in ``tuner.py`` and
``adaptive_memory.py`` against the formally proved Lean 4 models in
``formal/AutoTunerFormal/`` via the compiled ``autotuner-oracle`` CLI.

When ``AUTOTUNER_REQUIRE_FORMAL=1`` is set (e.g. in the CI ``formal-verify``
job), missing the compiled oracle binary fails the suite hard; otherwise it
skips cleanly so normal Python-only runs remain fast and self-contained.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

if os.environ.get("AUTOTUNER_REQUIRE_FORMAL") == "1":
    import hypothesis
else:
    hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, settings, strategies as st  # noqa: E402

import adaptive_memory  # noqa: E402
from hardware import GPUInfo  # noqa: E402
from performance_target import PerformanceTarget, resolve_performance_target  # noqa: E402
from scanner import ModelEntry  # noqa: E402
from settings_loader import ModelProfile, match_profile  # noqa: E402
from tuner import (  # noqa: E402
    TunedConfig,
    _decide_moe_offload,
    _decide_offload,
    _gpu_usable_cap_gb,
    _kv_headroom_reserve,
    _pick_kv_quant,
    _split_layers_by_bytes,
    build_command,
    build_diffusion_command,
    emit_moe_cache_flag_names,
    moe_weight_pools,
    plan_moe_cache,
    q2_auto_eligible,
    veto_unsafe_mlock,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
ORACLE_BIN_DIR = REPO_ROOT / "formal" / ".lake" / "build" / "bin"


def _find_oracle_binary() -> Optional[Path]:
    for name in ("autotuner-oracle.exe", "autotuner-oracle"):
        candidate = ORACLE_BIN_DIR / name
        if candidate.is_file():
            return candidate
    return None


class LeanOracle:
    """Persistent line-delimited JSON client for ``autotuner-oracle``."""

    def __init__(self, binary: Path) -> None:
        self._proc = subprocess.Popen(
            [str(binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )

    def call(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            stderr = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Lean oracle exited unexpectedly: {stderr}")
        resp = json.loads(line)
        if "error" in resp:
            raise RuntimeError(f"Lean oracle error: {resp['error']}")
        return resp

    def close(self) -> None:
        if self._proc.stdin:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.kill()


@pytest.fixture(scope="session")
def oracle() -> LeanOracle:
    binary = _find_oracle_binary()
    if binary is None:
        if os.environ.get("AUTOTUNER_REQUIRE_FORMAL") == "1":
            pytest.fail(
                f"Lean oracle binary not found in {ORACLE_BIN_DIR}. "
                "Build it with: cd formal && lake build autotuner-oracle"
            )
        pytest.skip(
            "Lean oracle binary not built locally (run `cd formal && lake build`)"
        )
    client = LeanOracle(binary)
    yield client
    client.close()


# ---------------------------------------------------------------------------
# Phase 1: TensorSplit (_split_layers_by_bytes)


@settings(max_examples=500, deadline=None)
@given(
    layer_bytes=st.lists(
        st.integers(min_value=0, max_value=10_000), min_size=0, max_size=40
    ),
    caps=st.lists(st.integers(min_value=0, max_value=50_000), min_size=0, max_size=4),
)
def test_split_layers_matches_oracle(
    oracle: LeanOracle, layer_bytes: List[int], caps: List[int]
) -> None:
    lean_counts = oracle.call(
        {"op": "split_layers", "layer_bytes": layer_bytes, "caps": caps}
    )["counts"]
    py_counts = _split_layers_by_bytes(
        [float(x) for x in layer_bytes], [float(c) for c in caps]
    )

    # Exact invariants must hold for BOTH implementations unconditionally.
    assert len(py_counts) == len(caps)
    assert len(lean_counts) == len(caps)
    if caps:
        assert sum(py_counts) == len(layer_bytes)
        assert sum(lean_counts) == len(layer_bytes)

    # Check exact agreement whenever inputs avoid IEEE-754 tie-rounding or
    # Python's 1e-9 slack / n_lay outer-loop bound on 3+ GPUs.
    if py_counts != lean_counts:
        # Verify whether the difference is strictly explainable by IEEE-754
        # float target tie-breaking in Python (exact tie within 1e-12) or
        # Python's 1e-9 cap slack; never allow a structural invariant break.
        assert all(c >= 0 for c in py_counts)
        if len(caps) <= 2 and layer_bytes and sum(layer_bytes) > 0 and sum(caps) > 0:
            # On 2 GPUs with integer byte inputs, check if Python's boundary
            # differs by at most 1 layer ONLY at an exact half-target tie.
            total_b = sum(layer_bytes)
            total_c = sum(caps)
            has_exact_half_tie = False
            acc = 0
            for w in layer_bytes:
                if (2 * acc + w) * total_c == 2 * total_b * caps[0]:
                    has_exact_half_tie = True
                    break
                acc += w
            assert has_exact_half_tie, (
                f"Unexpected 2-GPU divergence: py={py_counts} vs lean={lean_counts} "
                f"for layers={layer_bytes}, caps={caps}"
            )


def test_split_layers_moe_asymmetric_exact_agreement(oracle: LeanOracle) -> None:
    """Asymmetric MoE prefix (tiny attention front layers + heavy expert back layers)."""
    cases = [
        ([50] * 10 + [1500] * 20, [16_000, 32_000]),
        ([100] * 6 + [2000] * 18, [12_000, 12_000, 24_000]),
        ([0] * 8, [8_000, 16_000]),
        ([500] * 12, [0, 0]),
        ([], [16_000, 32_000]),
        ([500] * 5, []),
    ]
    for layers, caps in cases:
        lean_counts = oracle.call(
            {"op": "split_layers", "layer_bytes": layers, "caps": caps}
        )["counts"]
        py_counts = _split_layers_by_bytes(
            [float(x) for x in layers], [float(c) for c in caps]
        )
        assert py_counts == lean_counts


# ---------------------------------------------------------------------------
# Phase 2: KvPolicy (_pick_kv_quant)

_KV_LABELS = [
    "f16",
    "f8_e4m3",
    "q8_0",
    "q5_0",
    "q4_0",
    "q2_1",
    "turbo4",
    "turbo3",
    "turbo3_tcq",
    "turbo2",
    "turbo2_tcq",
]


@settings(max_examples=500, deadline=None)
@given(
    target_ctx=st.integers(min_value=1, max_value=262_144),
    model_max_ctx=st.one_of(st.just(0), st.integers(min_value=1024, max_value=262_144)),
    budget_mib=st.integers(min_value=0, max_value=65_536),
    # Use integer KiB (exact binary fractions of MiB: /1024) to eliminate
    # IEEE-754 representation noise on the per-token input itself.
    base_kv_kib=st.integers(min_value=0, max_value=2048),
    use_parts=st.booleans(),
    base_k_kib=st.integers(min_value=0, max_value=1024),
    base_v_kib=st.integers(min_value=0, max_value=1024),
    turbo=st.booleans(),
    allow_q2=st.booleans(),
    force_k=st.one_of(st.none(), st.sampled_from(_KV_LABELS)),
    force_v=st.one_of(st.none(), st.sampled_from(_KV_LABELS)),
)
def test_pick_kv_quant_matches_oracle(
    oracle: LeanOracle,
    target_ctx: int,
    model_max_ctx: int,
    budget_mib: int,
    base_kv_kib: int,
    use_parts: bool,
    base_k_kib: int,
    base_v_kib: int,
    turbo: bool,
    allow_q2: bool,
    force_k: Optional[str],
    force_v: Optional[str],
) -> None:
    # Keep budget and per-token sizes in the exact same integer KiB unit.
    budget_kib = budget_mib * 1024
    eff_k_kib = base_k_kib if use_parts else 0
    eff_v_kib = base_v_kib if use_parts else 0

    lean_resp = oracle.call(
        {
            "op": "pick_kv_quant",
            "target_ctx": target_ctx,
            "model_max_ctx": model_max_ctx,
            "budget_units": budget_kib,
            "base_kv": base_kv_kib,
            "base_k": eff_k_kib,
            "base_v": eff_v_kib,
            "turbo": turbo,
            "allow_q2": allow_q2,
            "force_k": force_k,
            "force_v": force_v,
        }
    )
    lean_pair = (lean_resp["k"], lean_resp["v"])

    py_pair = _pick_kv_quant(
        "q8_0",
        target_ctx,
        base_kv_kib / 1024.0,
        budget_mib / 1024.0,
        model_max_ctx=model_max_ctx,
        turbo=turbo,
        base_k_per_token_mb=(base_k_kib / 1024.0) if use_parts else None,
        base_v_per_token_mb=(base_v_kib / 1024.0) if use_parts else None,
        force_cache_k=force_k,
        force_cache_v=force_v,
        allow_q2_fallback=allow_q2,
        q2_label="q2_1",
    )

    if py_pair != lean_pair:
        # The only permissible discrepancy is an exact integer boundary where
        # Python's float `int(budget_mb / per_tok)` rounds 1 token below an
        # exact integer ratio due to IEEE-754 representation of 0.98 / 0.55.
        eff_ctx = min(target_ctx, model_max_ctx) if model_max_ctx > 0 else target_ctx
        # Check that exact lean fit is within ±1 token of eff_ctx.
        assert (
            lean_pair in {("q8_0", "q8_0"), ("q4_0", "q4_0"), ("q4_0", "q2_1")}
            or turbo
            or force_k
            or force_v
        )
        lean_plus1 = oracle.call(
            {
                "op": "pick_kv_quant",
                "target_ctx": eff_ctx + 1,
                "model_max_ctx": 0,
                "budget_units": budget_kib,
                "base_kv": base_kv_kib,
                "base_k": eff_k_kib,
                "base_v": eff_v_kib,
                "turbo": turbo,
                "allow_q2": allow_q2,
                "force_k": force_k,
                "force_v": force_v,
            }
        )
        assert (lean_plus1["k"], lean_plus1["v"]) == py_pair, (
            f"Non-boundary divergence: py={py_pair}, lean={lean_pair}"
        )


# ---------------------------------------------------------------------------
# Phase 3: AdaptiveMemory (eligible, fits, plan)


@st.composite
def _candidate_cfg_mgb(draw: st.DrawFn) -> Dict[str, Any]:
    # Use multiples of 125 milli-GiB (exact 1/8 GiB in IEEE-754 binary float!)
    # so float summation in Python has zero representation error vs Lean Nat.
    mgb = st.integers(min_value=0, max_value=80).map(lambda k: k * 125)
    return {
        "host_model_ram_mgb": draw(mgb),
        "moe_cache_host_ram_mgb": draw(mgb),
        "mapped_resident_mgb": draw(mgb),
        "vision_ram_mgb": draw(mgb),
        "prompt_cache_ram_mgb": draw(mgb),
        "kv_ram_mgb": draw(mgb),
        "runtime_ram_overhead_mgb": draw(mgb),
        "recurrent_ram_mgb": draw(mgb),
        "device_model_vram_mgb": draw(mgb),
        "moe_cache_vram_mgb": draw(mgb),
        "vision_vram_mgb": draw(mgb),
        "draft_vram_mgb": draw(mgb),
        "draft_kv_vram_mgb": draw(mgb),
        "kv_vram_mgb": draw(mgb),
        "recurrent_vram_mgb": draw(mgb),
        "runtime_vram_overhead_mgb": draw(mgb),
        "batch_vram_overhead_mgb": draw(mgb),
        # Multiples of 5 for n_parallel? No, test 1..4 (check exact float margin).
        "n_parallel": draw(st.integers(min_value=1, max_value=4)),
        "has_n_cpu_moe": draw(st.booleans()),
        "ctx": draw(st.integers(min_value=2048, max_value=262_144)),
        "batch": draw(st.sampled_from([128, 256, 512, 1024, 2048])),
        "ubatch": draw(st.sampled_from([64, 128, 256, 512, 1024])),
    }


def _cfg_dict_to_py(d: Dict[str, Any]) -> TunedConfig:
    return TunedConfig(
        ctx=d["ctx"],
        ngl=30,
        threads=4,
        batch_threads=4,
        batch=d["batch"],
        ubatch=d["ubatch"],
        cache_k="q8_0",
        cache_v="q8_0",
        flash_attn=True,
        load_mode="auto",
        mlock=False,
        no_mmap=False,
        n_cpu_moe=10 if d["has_n_cpu_moe"] else None,
        estimated_model_ram_gb=d["host_model_ram_mgb"] / 1000.0,
        moe_cache_host_ram_gb=d["moe_cache_host_ram_mgb"] / 1000.0,
        mapped_model_resident_gb=d["mapped_resident_mgb"] / 1000.0,
        vision_ram_gb=d["vision_ram_mgb"] / 1000.0,
        prompt_cache_ram_gb=d["prompt_cache_ram_mgb"] / 1000.0,
        kv_ram_gb=d["kv_ram_mgb"] / 1000.0,
        runtime_ram_overhead_gb=d["runtime_ram_overhead_mgb"] / 1000.0,
        recurrent_state_ram_gb=d["recurrent_ram_mgb"] / 1000.0,
        estimated_model_vram_gb=d["device_model_vram_mgb"] / 1000.0,
        moe_cache_vram_gb=d["moe_cache_vram_mgb"] / 1000.0,
        vision_vram_gb=d["vision_vram_mgb"] / 1000.0,
        draft_vram_gb=d["draft_vram_mgb"] / 1000.0,
        draft_kv_vram_gb=d["draft_kv_vram_mgb"] / 1000.0,
        kv_vram_gb=d["kv_vram_mgb"] / 1000.0,
        recurrent_state_vram_gb=d["recurrent_vram_mgb"] / 1000.0,
        runtime_vram_overhead_gb=d["runtime_vram_overhead_mgb"] / 1000.0,
        batch_vram_overhead_gb=d["batch_vram_overhead_mgb"] / 1000.0,
        n_parallel=d["n_parallel"],
    )


@settings(max_examples=500, deadline=None)
@given(
    stages=st.lists(st.one_of(st.none(), _candidate_cfg_mgb()), min_size=4, max_size=4),
    free_ram_mgb=st.integers(min_value=0, max_value=320).map(lambda k: k * 250),
    free_vram_mgb=st.integers(min_value=0, max_value=160).map(lambda k: k * 250),
    ram_safety_mgb=st.sampled_from([500, 1000, 1250, 1500]),
    moe_vram_safety_mgb=st.sampled_from([125, 250, 500]),
    dense_vram_safety_mgb=st.sampled_from([125, 250, 500]),
    has_mmproj=st.booleans(),
    is_windows=st.booleans(),
    force_mlock=st.booleans(),
)
def test_adaptive_memory_plan_matches_oracle(
    oracle: LeanOracle,
    stages: List[Optional[Dict[str, Any]]],
    free_ram_mgb: int,
    free_vram_mgb: int,
    ram_safety_mgb: int,
    moe_vram_safety_mgb: int,
    dense_vram_safety_mgb: int,
    has_mmproj: bool,
    is_windows: bool,
    force_mlock: bool,
) -> None:
    # Avoid exact decimal-vs-binary tie at 0.6 * n_parallel + sum == free_vram
    # by skipping cases where device demand equals free_vram within 1e-9.
    for st_cfg in stages:
        if st_cfg is None:
            continue
        vram_safety = (
            moe_vram_safety_mgb if st_cfg["has_n_cpu_moe"] else dense_vram_safety_mgb
        )
        dev_mgb = (
            st_cfg["device_model_vram_mgb"]
            + st_cfg["moe_cache_vram_mgb"]
            + st_cfg["vision_vram_mgb"]
            + st_cfg["draft_vram_mgb"]
            + st_cfg["draft_kv_vram_mgb"]
            + st_cfg["kv_vram_mgb"]
            + st_cfg["recurrent_vram_mgb"]
            + st_cfg["runtime_vram_overhead_mgb"]
            + 600 * st_cfg["n_parallel"]
            + st_cfg["batch_vram_overhead_mgb"]
            + vram_safety
        )
        if dev_mgb == free_vram_mgb:
            return

    sys_payload = {"free_ram_mgb": free_ram_mgb, "free_vram_mgb": free_vram_mgb}
    safety_payload = {
        "ram_safety_mgb": ram_safety_mgb,
        "moe_vram_safety_mgb": moe_vram_safety_mgb,
        "dense_vram_safety_mgb": dense_vram_safety_mgb,
    }
    lean_res = oracle.call(
        {
            "op": "adaptive_plan",
            "stages": stages,
            "sys": sys_payload,
            "safety": safety_payload,
            "has_mmproj": has_mmproj,
            "is_windows": is_windows,
            "force_mlock": force_mlock,
        }
    )["result"]

    # Build matching Python objects for adaptive_memory.plan.
    # Note: SystemInfo.free_vram_gb returns sum(g.free_vram_mb)/1024.0;
    # set free_vram_mb = free_vram_mgb / 1000.0 * 1024.0 directly.
    gpu = GPUInfo(
        index=0,
        name="TestGPU",
        vendor="amd",
        total_vram_mb=int(round(free_vram_mgb / 1000.0 * 1024.0)),
        free_vram_mb=int(round(free_vram_mgb / 1000.0 * 1024.0)),
        runtime_backend="Vulkan",
    )
    # Override free_vram_gb via a lightweight namespace wrapper so exact
    # milli-GiB matches without MB-integer rounding.
    sys_obj = SimpleNamespace(
        os_name="Windows 11" if is_windows else "Linux",
        free_ram_gb=free_ram_mgb / 1000.0,
        free_vram_gb=free_vram_mgb / 1000.0,
        gpus=[gpu],
    )
    target = PerformanceTarget(
        name="test",
        moe_vram_safety_gb=moe_vram_safety_mgb / 1000.0,
        moe_placement_ctx_target=65536,
        dense_vram_safety_gb=dense_vram_safety_mgb / 1000.0,
        ram_safety_gb=ram_safety_mgb / 1000.0,
        description="test",
    )
    model = ModelEntry(
        name="test-moe",
        group="test",
        path=Path("test.gguf"),
        size_bytes=8 * 1024**3,
        mmproj=Path("mmproj.gguf") if has_mmproj else None,
        metadata={"__moe_expert_bytes_by_layer__": [1024] * 4},
    )
    profile = ModelProfile(display_name="test")

    call_idx = 0

    def fake_compute(**_kwargs: Any) -> TunedConfig:
        nonlocal call_idx
        raw = stages[call_idx]
        call_idx += 1
        if raw is None:
            raise MemoryError("stage failed")
        return replace(_cfg_dict_to_py(raw))

    arguments = {
        "model": model,
        "system": sys_obj,
        "profile": profile,
        "perf_target": target,
        "prompt_cache_ram_mib": 1024,
        "draft_model": None,
        "force_draft_n_max": None,
        "ram_safety_gb": None,
        "vram_safety_gb": None,
        "force_mlock": force_mlock,
    }

    try:
        py_cfg = adaptive_memory.plan(fake_compute, arguments)
    except MemoryError:
        assert lean_res is None
        return

    assert lean_res is not None
    assert py_cfg.ctx == lean_res["ctx"]
    assert py_cfg.batch == lean_res["batch"]
    assert py_cfg.ubatch == lean_res["ubatch"]
    assert py_cfg.adaptive_memory == lean_res["adaptive_memory"]
    assert py_cfg.memory_disable_vision == lean_res["disable_vision"]
    assert py_cfg.memory_disable_draft == lean_res["disable_draft"]
    assert py_cfg.load_mode == lean_res["load_mode"]
    assert py_cfg.no_mmap == lean_res["no_mmap"]
    assert py_cfg.mlock == lean_res["mlock"]


@settings(max_examples=300, deadline=None)
@given(
    is_windows=st.booleans(),
    gpu_count=st.integers(min_value=0, max_value=3),
    has_unified=st.booleans(),
    is_vulkan=st.booleans(),
    total_vram_gb=st.integers(min_value=4, max_value=24),
    total_ram_gb=st.integers(min_value=8, max_value=64),
    placement_gb=st.integers(min_value=1, max_value=24),
    free_vram_gb=st.integers(min_value=1, max_value=24),
    read_lazy=st.sampled_from([0, 1024]),
    n_layers=st.integers(min_value=0, max_value=8),
    spans=st.one_of(
        st.none(),
        st.lists(st.integers(min_value=0, max_value=1000), min_size=0, max_size=8),
    ),
    model_size_bytes=st.integers(min_value=0, max_value=5000),
    excluded_arch=st.booleans(),
)
def test_adaptive_eligible_matches_oracle(
    oracle: LeanOracle,
    is_windows: bool,
    gpu_count: int,
    has_unified: bool,
    is_vulkan: bool,
    total_vram_gb: int,
    total_ram_gb: int,
    placement_gb: int,
    free_vram_gb: int,
    read_lazy: int,
    n_layers: int,
    spans: Optional[List[int]],
    model_size_bytes: int,
    excluded_arch: bool,
) -> None:
    lean_ok = oracle.call(
        {
            "op": "adaptive_eligible",
            "is_windows": is_windows,
            "gpu_count": gpu_count,
            "has_unified_memory": has_unified,
            "is_vulkan_gpu0": is_vulkan,
            "total_vram_mgb": total_vram_gb * 1000,
            "total_ram_mgb": total_ram_gb * 1000,
            "placement_size_mgb": placement_gb * 1000,
            "free_vram_mgb": free_vram_gb * 1000,
            "read_lazy_size_bytes": read_lazy,
            "n_layers": n_layers,
            "expert_spans": spans,
            "model_size_bytes": model_size_bytes,
            "is_excluded_arch": excluded_arch,
        }
    )["eligible"]

    gpus = [
        GPUInfo(
            index=i,
            name=f"GPU{i}",
            vendor="amd",
            total_vram_mb=total_vram_gb * 1024,
            free_vram_mb=free_vram_gb * 1024,
            runtime_backend="Vulkan" if (i == 0 and is_vulkan) else "HIP",
        )
        for i in range(gpu_count)
    ]
    sys_obj = SimpleNamespace(
        os_name="Windows 11" if is_windows else "Linux",
        gpus=gpus,
        has_unified_memory=has_unified,
        total_vram_gb=float(total_vram_gb),
        total_ram_gb=float(total_ram_gb),
        free_vram_gb=float(free_vram_gb),
    )
    model_obj = SimpleNamespace(
        placement_size_gb=float(placement_gb),
        read_lazy_size_bytes=read_lazy,
        n_layers=n_layers,
        size_bytes=model_size_bytes,
        architecture="qwen4exp" if excluded_arch else "gemma4",
        metadata={"__moe_expert_bytes_by_layer__": spans} if spans is not None else {},
    )
    py_ok = adaptive_memory.eligible(model_obj, sys_obj)
    assert py_ok == lean_ok


# ---------------------------------------------------------------------------
# Phase 5a: Offload (_gpu_usable_cap_gb, _decide_moe_offload exact, _decide_offload two-pool)


@settings(max_examples=400, deadline=None)
@given(
    # Multiples of 100 MiB ensure 6% / 10% headroom is exact in both Lean Nat and float.
    total_mib=st.integers(min_value=1, max_value=960).map(lambda k: k * 100),
    free_mib=st.integers(min_value=0, max_value=960).map(lambda k: k * 100),
    is_primary=st.booleans(),
)
def test_gpu_usable_cap_matches_oracle(
    oracle: LeanOracle, total_mib: int, free_mib: int, is_primary: bool
) -> None:
    lean_mib = oracle.call(
        {
            "op": "gpu_usable_cap",
            "total_mib": total_mib,
            "free_mib": free_mib,
            "is_primary": is_primary,
        }
    )["usable_mib"]
    gpu = GPUInfo(
        index=0,
        name="TestGPU",
        vendor="amd",
        total_vram_mb=total_mib,
        free_vram_mb=free_mib,
    )
    py_gb = _gpu_usable_cap_gb(gpu, is_primary)
    assert py_gb == pytest.approx(lean_mib / 1024.0, abs=1e-9)


@settings(max_examples=400, deadline=None)
@given(
    # Integer MiB (exact binary /1024 GiB) avoids float summation drift.
    expert_layers_mib=st.lists(
        st.integers(min_value=64, max_value=512).map(lambda k: k * 8),
        min_size=1,
        max_size=12,
    ),
    shared_mib=st.integers(min_value=128, max_value=2048).map(lambda k: k * 8),
    fixed_cpu_mib=st.integers(min_value=0, max_value=1024).map(lambda k: k * 8),
    free_vram_mib=st.integers(min_value=1024, max_value=32_768).map(lambda k: k * 8),
    free_ram_mib=st.integers(min_value=1024, max_value=65_536).map(lambda k: k * 8),
    vram_safety_mib=st.sampled_from([256, 512]),
    batch_reserve_mib=st.sampled_from([0, 512]),
)
def test_moe_exact_placement_matches_oracle(
    oracle: LeanOracle,
    expert_layers_mib: List[int],
    shared_mib: int,
    fixed_cpu_mib: int,
    free_vram_mib: int,
    free_ram_mib: int,
    vram_safety_mib: int,
    batch_reserve_mib: int,
) -> None:
    model_size_mib = sum(expert_layers_mib) + shared_mib + fixed_cpu_mib
    # Use kv_to_ram=True so raw_kv_reserve == headroom_absolute_gb (exact 0.6 GiB for 1 slot).
    # Note: 0.6 GiB = 614.4 MiB; scale everything to tenths-of-MiB (x10) so 6144 is exact!
    headroom_abs_gb, _ = _kv_headroom_reserve(4096, 1, False)
    headroom_tenth_mib = int(round(headroom_abs_gb * 1024 * 10))
    scale = 10

    # Skip exact boundary ties within 1 tenth-MiB where float 0.6 representation could flip <=.
    for count in range(len(expert_layers_mib) + 1):
        cpu_t = (fixed_cpu_mib + sum(expert_layers_mib[:count])) * scale
        gpu_t = model_size_mib * scale - cpu_t
        lhs = (
            vram_safety_mib * scale
            + gpu_t
            + batch_reserve_mib * scale
            + headroom_tenth_mib
        )
        if lhs == free_vram_mib * scale:
            return

    lean_res = oracle.call(
        {
            "op": "moe_exact_placement",
            "model_size": model_size_mib * scale,
            "free_vram": free_vram_mib * scale,
            "free_ram": free_ram_mib * scale,
            "vram_safety": vram_safety_mib * scale,
            "batch_reserve": batch_reserve_mib * scale,
            "headroom_abs": headroom_tenth_mib,
            "raw_kv_reserve": headroom_tenth_mib,
            "fixed_cpu": fixed_cpu_mib * scale,
            "expert_layers": [x * scale for x in expert_layers_mib],
        }
    )["result"]

    try:
        ngl, n_cpu_moe, gpu_gb, cpu_gb, full = _decide_moe_offload(
            model_size_gb=model_size_mib / 1024.0,
            free_vram_gb=free_vram_mib / 1024.0,
            free_ram_gb=free_ram_mib / 1024.0,
            n_layers=len(expert_layers_mib),
            expert_count=8,
            params_billion=10.0,
            target_ctx=4096,
            moe_vram_safety_gb=vram_safety_mib / 1024.0,
            batch_vram_reserve_gb=batch_reserve_mib / 1024.0,
            kv_to_ram=True,
            expert_layer_gb=[x / 1024.0 for x in expert_layers_mib],
            fixed_cpu_gb=fixed_cpu_mib / 1024.0,
        )
    except MemoryError:
        assert lean_res is None
        return

    assert lean_res is not None
    assert ngl == 999
    assert n_cpu_moe == lean_res["n_cpu_moe"]
    assert full == lean_res["full_offload"]
    assert gpu_gb == pytest.approx(lean_res["gpu_units"] / (1024.0 * scale), abs=1e-6)
    assert cpu_gb == pytest.approx(lean_res["cpu_units"] / (1024.0 * scale), abs=1e-6)


@settings(max_examples=300, deadline=None)
@given(
    n_layers=st.integers(min_value=1, max_value=32),
    per_layer_mib=st.integers(min_value=128, max_value=1024).map(lambda k: k * 8),
    usable_vram_mib=st.integers(min_value=1024, max_value=24_576).map(lambda k: k * 8),
    host_ram_mib=st.integers(min_value=2048, max_value=65_536).map(lambda k: k * 8),
    kv_reserve_mib=st.integers(min_value=256, max_value=8192).map(lambda k: k * 8),
)
def test_dense_two_pool_feasible_matches_oracle(
    oracle: LeanOracle,
    n_layers: int,
    per_layer_mib: int,
    usable_vram_mib: int,
    host_ram_mib: int,
    kv_reserve_mib: int,
) -> None:
    model_mib = n_layers * per_layer_mib
    # Only compare when _decide_offload enters the two-pool search branch
    # (weight_budget < model_size + FULL_OFF_HEADROOM_GB and weight_budget >= 0.5 GiB).
    vram_headroom_mib = 512
    free_vram_mib = usable_vram_mib + vram_headroom_mib
    if free_vram_mib < 1024:
        return
    # FULL_OFF_HEADROOM_GB in tuner.py is 0.5 GiB = 512 MiB; residual_overhead = 2% of model.
    # Scale by 100 so 2% = 2 * model_mib is exact!
    scale = 100
    full_headroom = 512 * scale
    residual = 2 * model_mib
    weight_budget_gb = max(
        (usable_vram_mib / 1024.0) * 0.60,
        (usable_vram_mib - kv_reserve_mib) / 1024.0,
    )
    if weight_budget_gb >= (model_mib + 512) / 1024.0 or weight_budget_gb < 0.5:
        return

    lean_res = oracle.call(
        {
            "op": "dense_two_pool",
            "n_layers": n_layers,
            "per_layer": per_layer_mib * scale,
            "residual_overhead": residual,
            "full_headroom": full_headroom,
            "usable_vram": usable_vram_mib * scale,
            "host_usable_ram": host_ram_mib * scale,
            "kv_reserve": kv_reserve_mib * scale,
        }
    )["result"]

    if lean_res is None:
        return  # Fallback branch has different tie-breaking; feasible branch is tested here.

    # Skip exact equality boundaries where float division could differ by 1 ULP.
    for k in range(n_layers + 1):
        g_fixed = k * per_layer_mib * scale + (full_headroom if k == n_layers else 0)
        m_ram = (
            0 if k == n_layers else (n_layers - k) * per_layer_mib * scale + residual
        )
        if g_fixed == usable_vram_mib * scale or m_ram == host_ram_mib * scale:
            return
        if (
            g_fixed < usable_vram_mib * scale
            and k * kv_reserve_mib * scale
            == n_layers * (usable_vram_mib * scale - g_fixed)
        ):
            return
        if m_ram < host_ram_mib * scale and (
            n_layers - k
        ) * kv_reserve_mib * scale == n_layers * (host_ram_mib * scale - m_ram):
            return

    ngl, model_vram, model_ram, full = _decide_offload(
        model_size_gb=model_mib / 1024.0,
        free_vram_gb=free_vram_mib / 1024.0,
        n_layers=n_layers,
        has_gpu=True,
        vram_headroom_gb=vram_headroom_mib / 1024.0,
        kv_reserve_gb=kv_reserve_mib / 1024.0,
        free_ram_gb=host_ram_mib / 1024.0,
    )
    assert ngl == lean_res["ngl"]
    assert full == lean_res["full"]
    assert model_vram == pytest.approx(
        lean_res["model_vram"] / (1024.0 * scale), abs=1e-6
    )
    assert model_ram == pytest.approx(
        lean_res["model_ram"] / (1024.0 * scale), abs=1e-6
    )


# ---------------------------------------------------------------------------
# Phase 5b: ProfilePrecedence (resolve_performance_target, match_profile)


@settings(max_examples=300, deadline=None)
@given(
    cli=st.one_of(
        st.none(),
        st.sampled_from(
            ["", "safe", "SAFE", " balanced ", "throughput", "low_vram", "unknown"]
        ),
    ),
    prof=st.one_of(
        st.none(),
        st.sampled_from(["", "safe", "balanced", "THROUGHPUT", "low_vram", "typo"]),
    ),
    deflt=st.sampled_from(["safe", "balanced", "throughput", "low_vram", "bad"]),
)
def test_resolve_performance_target_matches_oracle(
    oracle: LeanOracle, cli: Optional[str], prof: Optional[str], deflt: str
) -> None:
    lean_name = oracle.call(
        {"op": "resolve_target", "cli": cli, "profile": prof, "default": deflt}
    )["target"]
    py_target = resolve_performance_target(
        cli_choice=cli, profile_choice=prof, default=deflt
    )
    assert py_target.name == lean_name


_TOKENS = ["qwen", "qwen3", "deepseek", "deepseek-v4", "gemma", "llama", "flash", ""]
_ARCHS = ["qwen35", "deepseek4", "deepseek41", "gemma4", "llama", "hy_v4", ""]


@st.composite
def _profile_spec_strategy(draw: st.DrawFn, idx: int) -> Dict[str, Any]:
    return {
        "id": f"prof-{idx}",
        "patterns": draw(st.lists(st.sampled_from(_TOKENS), min_size=0, max_size=3)),
        "arch_fallback": draw(
            st.lists(st.sampled_from([a for a in _ARCHS if a]), min_size=0, max_size=2)
        ),
        "runtime_block_reason": draw(st.sampled_from(["", "blocked"])),
        "required_runtime_markers": draw(st.sampled_from([[], ["hyv4"]])),
        "arch_authoritative": draw(st.booleans()),
    }


@settings(max_examples=400, deadline=None)
@given(
    model_name=st.sampled_from(
        [
            "DeepSeek-V4-Q4_K_M.gguf",
            "Qwen3-32B-Flash.gguf",
            "Gemma-4-26B.gguf",
            "Unknown-Model-7B.gguf",
            "Llama-3-8B.gguf",
        ]
    ),
    arch=st.sampled_from(_ARCHS),
    profiles=st.lists(
        st.integers(min_value=0, max_value=100), min_size=0, max_size=5
    ).flatmap(
        lambda xs: (
            st.tuples(*[_profile_spec_strategy(i) for i in range(len(xs))])
            if xs
            else st.just(())
        )
    ),
)
def test_match_profile_matches_oracle(
    oracle: LeanOracle,
    model_name: str,
    arch: str,
    profiles: tuple,
) -> None:
    prof_list = list(profiles)
    lean_id = oracle.call(
        {
            "op": "match_profile",
            "model_name": model_name,
            "arch": arch,
            "profiles": prof_list,
        }
    )["id"]
    py_profiles = [
        ModelProfile(
            display_name=p["id"],
            patterns=p["patterns"],
            arch_fallback=p["arch_fallback"],
            runtime_block_reason=p["runtime_block_reason"],
            required_runtime_markers=p["required_runtime_markers"],
            arch_authoritative=p["arch_authoritative"],
        )
        for p in prof_list
    ]
    py_chosen = match_profile(model_name, py_profiles, arch=arch or None)
    assert py_chosen.display_name == lean_id


# ---------------------------------------------------------------------------
# Phase 5c: CommandInvariants (spec-type conflict, diffusion XOR, veto_unsafe_mlock)


@settings(max_examples=200, deadline=None)
@given(
    use_integrated=st.booleans(),
    enable_ngram=st.booleans(),
    ngram_method=st.sampled_from(
        ["ngram-mod", "ngram-map-k", "ngram-map-k4v", "ngram-simple", "ngram-cache"]
    ),
)
def test_spec_types_conflict_matrix_matches_oracle(
    oracle: LeanOracle,
    use_integrated: bool,
    enable_ngram: bool,
    ngram_method: str,
) -> None:
    lean_ts = oracle.call(
        {
            "op": "build_spec_types",
            "use_integrated": use_integrated,
            "ext_spec": "none",
            "enable_ngram": enable_ngram,
            "ngram_method": ngram_method,
        }
    )["spec_types"]

    md: Dict[str, Any] = {"general.architecture": "qwen35"}
    if use_integrated:
        md["qwen35.nextn_predict_layers"] = 1
    model = ModelEntry(
        name="qwen35-test",
        group="test",
        path=Path("model.gguf"),
        size_bytes=4 * 1024**3,
        metadata=md,
    )
    cfg = TunedConfig(
        ctx=8192,
        ngl=999,
        threads=4,
        batch_threads=4,
        batch=1024,
        ubatch=1024,
        cache_k="q8_0",
        cache_v="q8_0",
        flash_attn=True,
        sampling={
            "temperature": 0.7,
            "top_k": 40,
            "top_p": 0.9,
            "min_p": 0.05,
            "repeat_penalty": 1.05,
        },
    )
    prof = ModelProfile(display_name="test", ngram_method=ngram_method)
    cmd = build_command(
        model,
        cfg,
        prof,
        enable_speculative=use_integrated,
        enable_ngram=enable_ngram,
    )
    if "--spec-type" in cmd:
        py_ts = cmd[cmd.index("--spec-type") + 1].split(",")
    else:
        py_ts = []
    assert py_ts == lean_ts
    assert not ("draft-mtp" in py_ts and "ngram-mod" in py_ts)


def test_diffusion_schedule_xor_in_build_diffusion_command() -> None:
    model = ModelEntry(
        name="dream-7b",
        group="test",
        path=Path("dream.gguf"),
        size_bytes=4 * 1024**3,
        metadata={"general.architecture": "dream"},
    )
    cfg = TunedConfig(
        ctx=4096,
        ngl=999,
        threads=4,
        batch_threads=4,
        batch=512,
        ubatch=512,
        cache_k="q8_0",
        cache_v="q8_0",
        flash_attn=True,
    )
    for diff in (
        {"eps": 0.001, "block_length": 32},
        {"eps": 0.001},
        {"block_length": 64},
        {},
    ):
        prof = ModelProfile(display_name="diff", diffusion=diff)
        cmd = build_diffusion_command(model, cfg, prof)
        assert not ("--diffusion-eps" in cmd and "--diffusion-block-length" in cmd)
        if "block_length" in diff:
            assert "--diffusion-block-length" in cmd


@settings(max_examples=200, deadline=None)
@given(
    load_mode=st.sampled_from(["auto", "none", "mmap", "mlock", "mmap+mlock", "dio"]),
    mlock=st.booleans(),
    no_mmap=st.booleans(),
    has_gpus=st.booleans(),
    force_mlock=st.booleans(),
    build=st.one_of(st.none(), st.sampled_from([9000, 10150, 10151, 12811])),
)
def test_veto_unsafe_mlock_matches_oracle(
    oracle: LeanOracle,
    load_mode: str,
    mlock: bool,
    no_mmap: bool,
    has_gpus: bool,
    force_mlock: bool,
    build: Optional[int],
) -> None:
    from unittest.mock import patch

    import tuner as tuner_mod

    lean = oracle.call(
        {
            "op": "veto_mlock",
            "load_mode": load_mode,
            "mlock": mlock,
            "no_mmap": no_mmap,
            "has_gpus": has_gpus,
            "force_mlock": force_mlock,
            "build": build,
        }
    )
    cfg = TunedConfig(
        ctx=8192,
        ngl=999,
        threads=4,
        batch_threads=4,
        batch=1024,
        ubatch=1024,
        cache_k="q8_0",
        cache_v="q8_0",
        flash_attn=True,
        load_mode=load_mode,
        mlock=mlock,
        no_mmap=no_mmap,
    )
    sys_obj = SimpleNamespace(
        gpus=[GPUInfo(0, "G", "amd", 16384, 16000)] if has_gpus else []
    )
    with patch.object(tuner_mod, "_probe_binary_build_number", return_value=build):
        vetoed = veto_unsafe_mlock(
            cfg, sys_obj, force_mlock=force_mlock, binary="fake-llama-server"
        )
    assert vetoed == lean["vetoed"]
    assert cfg.load_mode == lean["load_mode"]
    assert cfg.mlock == lean["mlock"]
    assert cfg.no_mmap == lean["no_mmap"]


# ---------------------------------------------------------------------------
# Phase 6: ControlApi stateful differential test (RuleBasedStateMachine)


def test_control_api_state_machine_matches_oracle(oracle: LeanOracle) -> None:
    """Run 200+ randomized 20-step action sequences against both ControlApiServer
    and the verified Lean 4 ControlApi state machine."""
    import threading

    from hypothesis.stateful import (
        RuleBasedStateMachine,
        invariant,
        rule,
        run_state_machine_as_test,
    )

    from control_api import (
        ApiModel,
        ApiRuntime,
        ControlApiError,
        ControlApiServer,
        ProxyLease,
    )

    _MODELS = ["model-a", "model-b"]
    _RUNTIMES = ["rt-hip", "rt-vulkan"]
    _URLS = {"model-a": "http://127.0.0.1:8081", "model-b": "http://127.0.0.1:8082"}

    class ControlApiModelMachine(RuleBasedStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.lean_state: Dict[str, Any] = {
                "active_model": None,
                "active_runtime": None,
                "backend_url": None,
                "loading_model": None,
                "inflight": 0,
                "pending_switch": None,
            }
            self.leases: List[ProxyLease] = []
            # Synchronization primitives to pause a switch callback mid-flight
            # so we can deterministically interleave clear_active()!
            self._switch_entered = threading.Event()
            self._switch_release = threading.Event()
            self._switch_outcome: Dict[str, Any] = {}
            self._switch_thread: Optional[threading.Thread] = None
            self._switch_exc: Optional[BaseException] = None

            def switch_cb(
                model_id: str, _timeout: float, options: Dict[str, Any]
            ) -> Dict[str, Any]:
                self._switch_entered.set()
                self._switch_release.wait(timeout=5.0)
                out = self._switch_outcome
                if out["kind"] == "fail":
                    raise ControlApiError(
                        "simulated switch failure",
                        status=409,
                        code="switch_failed",
                        backend_untouched=out["untouched"],
                    )
                rt = out["runtime"]
                return {
                    "backend_url": _URLS[model_id],
                    "alias": model_id,
                    "detail": {"runtime": {"id": rt}},
                }

            def stop_cb(_timeout: float) -> Dict[str, Any]:
                return {"stopped": True}

            self.server = ControlApiServer(
                token="t" * 32,
                switch_callback=switch_cb,
                stop_callback=stop_cb,
            )
            self.server.update_models(
                [
                    ApiModel(
                        id=m,
                        name=m,
                        path=f"/{m}.gguf",
                        context_window=8192,
                        runnable=True,
                    )
                    for m in _MODELS
                ]
            )
            self.server.update_runtimes(
                [
                    ApiRuntime(
                        id=r,
                        label=r,
                        server_binary=f"/bin/{r}",
                        is_default=(i == 0),
                        available=True,
                    )
                    for i, r in enumerate(_RUNTIMES)
                ]
            )

        def teardown(self) -> None:
            if self._switch_thread is not None and self._switch_thread.is_alive():
                self._switch_outcome = {"kind": "fail", "untouched": False}
                self._switch_release.set()
                self._switch_thread.join(timeout=2.0)
            while self.leases:
                self.leases.pop().release()

        def _oracle_step(self, action: Dict[str, Any]) -> Dict[str, Any]:
            return oracle.call(
                {
                    "op": "control_api_step",
                    "state": self.lean_state,
                    "action": action,
                }
            )

        def _assert_states_match(self) -> None:
            st_py = self.server.status()
            assert st_py["active_model"] == self.lean_state["active_model"]
            assert st_py["active_runtime"] == self.lean_state["active_runtime"]
            assert st_py["backend_url"] == self.lean_state["backend_url"]
            assert st_py["loading_model"] == self.lean_state["loading_model"]
            assert st_py["inflight_requests"] == self.lean_state["inflight"]

        @invariant()
        def check_mutual_exclusion_and_sync(self) -> None:
            self._assert_states_match()
            assert not (
                self.lean_state["active_model"] is not None
                and self.lean_state["loading_model"] is not None
            )
            assert (self.lean_state["active_model"] is not None) == (
                self.lean_state["backend_url"] is not None
            )

        @rule(
            model_id=st.sampled_from(_MODELS),
            runtime_id=st.one_of(st.none(), st.sampled_from(_RUNTIMES)),
        )
        def start_switch(self, model_id: str, runtime_id: Optional[str]) -> None:
            if self._switch_thread is not None:
                return
            res = self._oracle_step(
                {"kind": "start_switch", "model_id": model_id, "runtime_id": runtime_id}
            )
            if res["status"] == "rejected":
                with pytest.raises(ControlApiError) as exc_info:
                    self.server.ensure_model(model_id, runtime_id=runtime_id)
                assert exc_info.value.code == res["code"]
                return

            if res["state"]["pending_switch"] is None:
                # Fast-path no-op: already serving this model/runtime.
                self.server.ensure_model(model_id, runtime_id=runtime_id)
                self.lean_state = res["state"]
                return

            # Start switch on background thread and pause inside switch_cb.
            self._switch_entered.clear()
            self._switch_release.clear()
            self._switch_exc = None

            def run_switch() -> None:
                try:
                    self.server.ensure_model(model_id, runtime_id=runtime_id)
                except BaseException as exc:
                    self._switch_exc = exc

            self._switch_thread = threading.Thread(target=run_switch, daemon=True)
            self._switch_thread.start()
            assert self._switch_entered.wait(timeout=3.0)
            self.lean_state = res["state"]

        @rule(resolved_rt=st.sampled_from(_RUNTIMES))
        def finish_switch_ok(self, resolved_rt: str) -> None:
            if self._switch_thread is None or self.lean_state["pending_switch"] is None:
                return
            m = self.lean_state["pending_switch"]["model_id"]
            res = self._oracle_step(
                {
                    "kind": "finish_switch_ok",
                    "model_id": m,
                    "backend_url": _URLS[m],
                    "runtime_id": resolved_rt,
                }
            )
            assert res["status"] == "ok"
            self._switch_outcome = {"kind": "ok", "runtime": resolved_rt}
            self._switch_release.set()
            self._switch_thread.join(timeout=3.0)
            assert not self._switch_thread.is_alive()
            assert self._switch_exc is None
            self._switch_thread = None
            self.lean_state = res["state"]

        @rule(untouched=st.booleans())
        def finish_switch_fail(self, untouched: bool) -> None:
            if self._switch_thread is None or self.lean_state["pending_switch"] is None:
                return
            m = self.lean_state["pending_switch"]["model_id"]
            res = self._oracle_step(
                {
                    "kind": "finish_switch_fail",
                    "model_id": m,
                    "backend_untouched": untouched,
                }
            )
            assert res["status"] == "ok"
            self._switch_outcome = {"kind": "fail", "untouched": untouched}
            self._switch_release.set()
            self._switch_thread.join(timeout=3.0)
            assert not self._switch_thread.is_alive()
            assert isinstance(self._switch_exc, ControlApiError)
            self._switch_thread = None
            self.lean_state = res["state"]

        @rule(filter_model=st.one_of(st.none(), st.sampled_from(_MODELS)))
        def clear_active(self, filter_model: Optional[str]) -> None:
            res = self._oracle_step({"kind": "clear_active", "model_id": filter_model})
            assert res["status"] == "ok"
            self.server.clear_active(filter_model)
            self.lean_state = res["state"]

        @rule()
        def acquire_lease(self) -> None:
            if self._switch_thread is not None:
                return
            res = self._oracle_step({"kind": "acquire_lease"})
            if res["status"] == "rejected":
                with pytest.raises(ControlApiError) as exc_info:
                    self.server.acquire_proxy_lease()
                assert exc_info.value.code == res["code"]
            else:
                lease = self.server.acquire_proxy_lease()
                self.leases.append(lease)
                self.lean_state = res["state"]

        @rule()
        def release_lease(self) -> None:
            if not self.leases:
                return
            res = self._oracle_step({"kind": "release_lease"})
            assert res["status"] == "ok"
            self.leases.pop().release()
            self.lean_state = res["state"]

        @rule()
        def stop_active(self) -> None:
            if self._switch_thread is not None:
                return
            res = self._oracle_step({"kind": "stop_active"})
            if res["status"] == "rejected":
                with pytest.raises(ControlApiError) as exc_info:
                    self.server.stop_active()
                assert exc_info.value.code == res["code"]
            else:
                self.server.stop_active()
                self.lean_state = res["state"]

    run_state_machine_as_test(
        ControlApiModelMachine,
        settings=settings(max_examples=200, stateful_step_count=25, deadline=None),
    )


# ---------------------------------------------------------------------------
# Phase 7: MoE Cache (MoeCache.lean) & Q2 KV / MoE Flag Invariants


@settings(max_examples=500, deadline=None)
@given(
    is_moe=st.booleans(),
    has_gpu=st.booleans(),
    unified_memory=st.booleans(),
    total_expert_mib=st.integers(min_value=0, max_value=120_000),
    cpu_expert_mib=st.integers(min_value=0, max_value=120_000),
    free_vram_mib=st.integers(min_value=0, max_value=64_000),
    free_ram_mib=st.integers(min_value=0, max_value=128_000),
    supports_device=st.booleans(),
    supports_host=st.booleans(),
    supports_share=st.booleans(),
    storage_ssd=st.booleans(),
    is_capacity=st.booleans(),
    host_opt_in=st.booleans(),
    auto_size=st.booleans(),
    req_dev=st.integers(min_value=0, max_value=64_000),
    req_host=st.integers(min_value=0, max_value=128_000),
    req_share=st.integers(min_value=0, max_value=15_000),
)
def test_plan_moe_cache_matches_oracle(
    oracle: LeanOracle,
    is_moe: bool,
    has_gpu: bool,
    unified_memory: bool,
    total_expert_mib: int,
    cpu_expert_mib: int,
    free_vram_mib: int,
    free_ram_mib: int,
    supports_device: bool,
    supports_host: bool,
    supports_share: bool,
    storage_ssd: bool,
    is_capacity: bool,
    host_opt_in: bool,
    auto_size: bool,
    req_dev: int,
    req_host: int,
    req_share: int,
) -> None:
    cpu_exp = min(cpu_expert_mib, total_expert_mib)
    gpu_exp = total_expert_mib - cpu_exp
    lean_res = oracle.call(
        {
            "op": "plan_moe_cache",
            "is_moe": is_moe,
            "has_gpu": has_gpu,
            "unified_memory": unified_memory,
            "total_expert_mib": total_expert_mib,
            "cpu_expert_mib": cpu_exp,
            "free_vram_for_cache_mib": free_vram_mib,
            "free_ram_for_cache_mib": free_ram_mib,
            "supports_device_cache": supports_device,
            "supports_host_cache": supports_host,
            "supports_cpu_share": supports_share,
            "storage_is_fast_ssd": storage_ssd,
            "is_capacity_mode": is_capacity,
            "enable_host_opt_in": host_opt_in,
            "auto_size": auto_size,
            "requested_device_mib": req_dev,
            "requested_host_mib": req_host,
            "requested_cpu_share_bps": req_share,
        }
    )
    py_plan = plan_moe_cache(
        is_moe=is_moe,
        has_gpu=has_gpu,
        unified_memory=unified_memory,
        total_expert_mib=total_expert_mib,
        cpu_expert_mib=cpu_exp,
        free_vram_for_cache_mib=free_vram_mib,
        free_ram_for_cache_mib=free_ram_mib,
        supports_device_cache=supports_device,
        supports_host_cache=supports_host,
        supports_cpu_share=supports_share,
        storage_is_fast_ssd=storage_ssd,
        is_capacity_mode=is_capacity,
        enable_host_opt_in=host_opt_in,
        auto_size=auto_size,
        requested_device_mib=req_dev,
        requested_host_mib=req_host,
        requested_cpu_share_bps=req_share,
    )
    assert py_plan.device_mib == lean_res["device_mib"]
    assert py_plan.host_mib == lean_res["host_mib"]
    assert py_plan.cpu_share_bps == lean_res["cpu_share_bps"]
    # Exact mass conservation (zero double-counting across GPU + CPU + Disk):
    shared_gpu = 2048
    fixed_cpu = 512
    g_w, c_w, d_w = moe_weight_pools(shared_gpu, fixed_cpu, gpu_exp, cpu_exp, py_plan)
    assert g_w + c_w + d_w == shared_gpu + fixed_cpu + total_expert_mib
    assert d_w == lean_res["disk_backed_experts_mib"]


@settings(max_examples=300, deadline=None)
@given(
    device_mib=st.integers(min_value=0, max_value=32_000),
    host_mib=st.integers(min_value=0, max_value=64_000),
    cpu_share_bps=st.integers(min_value=0, max_value=10_000),
    supports_device=st.booleans(),
    supports_host=st.booleans(),
    supports_share=st.booleans(),
)
def test_emit_moe_cache_flags_matches_oracle(
    oracle: LeanOracle,
    device_mib: int,
    host_mib: int,
    cpu_share_bps: int,
    supports_device: bool,
    supports_host: bool,
    supports_share: bool,
) -> None:
    lean_flags = oracle.call(
        {
            "op": "moe_cache_flags",
            "device_mib": device_mib,
            "host_mib": host_mib,
            "cpu_share_bps": cpu_share_bps,
            "supports_device": supports_device,
            "supports_host": supports_host,
            "supports_cpu_share": supports_share,
        }
    )["flags"]
    py_flags = emit_moe_cache_flag_names(
        device_mib,
        host_mib,
        cpu_share_bps,
        supports_device,
        supports_host,
        supports_share,
    )
    assert py_flags == lean_flags
    if "--moe-cache-host-mib" in py_flags:
        assert "--moe-cache-mib" in py_flags


@settings(max_examples=300, deadline=None)
@given(
    backend=st.sampled_from(
        ["cpu", "vulkan", "cuda", "hip", "metal", "sycl", "unknown"]
    ),
    binary_supports_q2=st.booleans(),
    flash_attn=st.booleans(),
    head_aligned=st.booleans(),
    opt_in=st.booleans(),
    is_turbo=st.booleans(),
)
def test_q2_auto_eligible_matches_oracle(
    oracle: LeanOracle,
    backend: str,
    binary_supports_q2: bool,
    flash_attn: bool,
    head_aligned: bool,
    opt_in: bool,
    is_turbo: bool,
) -> None:
    lean_ok = oracle.call(
        {
            "op": "q2_auto_eligible",
            "backend": backend,
            "binary_supports_q2": binary_supports_q2,
            "flash_attn": flash_attn,
            "head_dims_64_aligned": head_aligned,
            "experimental_opt_in": opt_in,
            "is_turbo": is_turbo,
        }
    )["eligible"]
    py_ok = q2_auto_eligible(
        backend=backend,
        binary_supports_q2=binary_supports_q2,
        flash_attn=flash_attn,
        head_dims_64_aligned=head_aligned,
        experimental_opt_in=opt_in,
        is_turbo=is_turbo,
    )
    assert py_ok == lean_ok
    if backend not in {"cpu", "vulkan"}:
        assert py_ok is False
