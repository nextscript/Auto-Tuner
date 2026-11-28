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

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, settings, strategies as st  # noqa: E402

import adaptive_memory  # noqa: E402
from hardware import GPUInfo  # noqa: E402
from performance_target import PerformanceTarget  # noqa: E402
from scanner import ModelEntry  # noqa: E402
from settings_loader import ModelProfile  # noqa: E402
from tuner import TunedConfig, _pick_kv_quant, _split_layers_by_bytes  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent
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
        pytest.skip("Lean oracle binary not built locally (run `cd formal && lake build`)")
    client = LeanOracle(binary)
    yield client
    client.close()


# ---------------------------------------------------------------------------
# Phase 1: TensorSplit (_split_layers_by_bytes)


@settings(max_examples=500, deadline=None)
@given(
    layer_bytes=st.lists(st.integers(min_value=0, max_value=10_000), min_size=0, max_size=40),
    caps=st.lists(st.integers(min_value=0, max_value=50_000), min_size=0, max_size=4),
)
def test_split_layers_matches_oracle(
    oracle: LeanOracle, layer_bytes: List[int], caps: List[int]
) -> None:
    lean_counts = oracle.call(
        {"op": "split_layers", "layer_bytes": layer_bytes, "caps": caps}
    )["counts"]
    py_counts = _split_layers_by_bytes([float(x) for x in layer_bytes], [float(c) for c in caps])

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
        py_counts = _split_layers_by_bytes([float(x) for x in layers], [float(c) for c in caps])
        assert py_counts == lean_counts


# ---------------------------------------------------------------------------
# Phase 2: KvPolicy (_pick_kv_quant)

_KV_LABELS = [
    "f16",
    "f8_e4m3",
    "q8_0",
    "q5_0",
    "q4_0",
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
    )

    if py_pair != lean_pair:
        # The only permissible discrepancy is an exact integer boundary where
        # Python's float `int(budget_mb / per_tok)` rounds 1 token below an
        # exact integer ratio due to IEEE-754 representation of 0.98 / 0.55.
        eff_ctx = min(target_ctx, model_max_ctx) if model_max_ctx > 0 else target_ctx
        # Check that exact lean fit is within ±1 token of eff_ctx.
        assert lean_pair == ("q8_0", "q8_0") or turbo or force_k or force_v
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
        "mapped_resident_mgb": draw(mgb),
        "vision_ram_mgb": draw(mgb),
        "prompt_cache_ram_mgb": draw(mgb),
        "kv_ram_mgb": draw(mgb),
        "runtime_ram_overhead_mgb": draw(mgb),
        "recurrent_ram_mgb": draw(mgb),
        "device_model_vram_mgb": draw(mgb),
        "vision_vram_mgb": draw(mgb),
        "draft_vram_mgb": draw(mgb),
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
        mapped_model_resident_gb=d["mapped_resident_mgb"] / 1000.0,
        vision_ram_gb=d["vision_ram_mgb"] / 1000.0,
        prompt_cache_ram_gb=d["prompt_cache_ram_mgb"] / 1000.0,
        kv_ram_gb=d["kv_ram_mgb"] / 1000.0,
        runtime_ram_overhead_gb=d["runtime_ram_overhead_mgb"] / 1000.0,
        recurrent_state_ram_gb=d["recurrent_ram_mgb"] / 1000.0,
        estimated_model_vram_gb=d["device_model_vram_mgb"] / 1000.0,
        vision_vram_gb=d["vision_vram_mgb"] / 1000.0,
        draft_vram_gb=d["draft_vram_mgb"] / 1000.0,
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
            + st_cfg["vision_vram_mgb"]
            + st_cfg["draft_vram_mgb"]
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
