import AutoTunerFormal.Basic
import AutoTunerFormal.AdaptiveMemory

/-!
# AutoTunerFormal.CommandInvariants

Formal specification and verification of CLI flag conflict and safety invariants:
- `tuner.py:build_command` speculative `--spec-type` conflict matrix (lines 7248–7278)
- `tuner.py:build_diffusion_command` schedule XOR (lines 6740–6759)
- `tuner.py:effective_load_mode` & `veto_unsafe_mlock` (lines 3973–4019)
- `tuner.py:build_command` adaptive-memory override normalization (lines 6961–6976)
- `tuner.py:build_command` multi-GPU external drafter device guard (lines 7291–7318)
-/

namespace AutoTunerFormal.CommandInvariants

open AutoTunerFormal.AdaptiveMemory (LoadMode)

/-! ## 1. Speculative decoding `--spec-type` conflict matrix -/

inductive NgramMethod where
  | ngramMod
  | ngramMapK
  | ngramMapK4v
  | ngramSimple
  | ngramCache
  deriving Repr, DecidableEq, BEq

def ngramMethodToStr : NgramMethod → String
  | .ngramMod    => "ngram-mod"
  | .ngramMapK   => "ngram-map-k"
  | .ngramMapK4v => "ngram-map-k4v"
  | .ngramSimple => "ngram-simple"
  | .ngramCache  => "ngram-cache"

inductive ExternalSpecType where
  | none
  | mtpHead
  | eagle3
  | dflash
  | dspark
  deriving Repr, DecidableEq, BEq

/-- Exact mirror of `tuner.py:build_command` lines 7248–7278. -/
def buildSpecTypes (useIntegrated : Bool) (extSpec : ExternalSpecType)
    (enableNgram : Bool) (ngramMethod : NgramMethod) : List String :=
  let ngramConflictsWithMtp := decide (ngramMethod = .ngramMod)
  let useNgram := enableNgram && !(useIntegrated && ngramConflictsWithMtp)
  let base : List String :=
    if useIntegrated then
      ["draft-mtp"]
    else
      match extSpec with
      | .mtpHead => ["draft-mtp"]
      | .eagle3  => ["draft-eagle3"]
      | .dflash  => ["draft-dflash"]
      | .dspark  => ["draft-dspark"]
      | .none    => []
  if useNgram then
    base ++ [ngramMethodToStr ngramMethod]
  else
    base

/-- Theorem 1: Integrated MTP (`draft-mtp`) is NEVER emitted together with `ngram-mod`
    (prevents llama.cpp #23154 mid-generation crash). -/
theorem spec_type_no_integrated_mtp_ngram_mod_conflict
    (extSpec : ExternalSpecType) (enableNgram : Bool) (ngramMethod : NgramMethod) :
    ¬("draft-mtp" ∈ buildSpecTypes true extSpec enableNgram ngramMethod ∧
      "ngram-mod" ∈ buildSpecTypes true extSpec enableNgram ngramMethod) := by
  cases extSpec <;> cases enableNgram <;> cases ngramMethod <;> decide

/-- Theorem 2: Integrated MTP + `ngram-map-k4v` IS explicitly allowed and emits both. -/
theorem spec_type_allows_mtp_with_ngram_map (extSpec : ExternalSpecType) :
    "draft-mtp" ∈ buildSpecTypes true extSpec true .ngramMapK4v ∧
    "ngram-map-k4v" ∈ buildSpecTypes true extSpec true .ngramMapK4v := by
  cases extSpec <;> decide

/-! ## 2. Diffusion schedule XOR (`build_diffusion_command`, lines 6740–6759) -/

inductive DiffusionScheduleFlag where
  | none
  | blockLength (n : Nat)
  | eps (epsScaled : Nat)
  deriving Repr, DecidableEq, BEq

/-- Exact mirror of `build_diffusion_command` eps vs. block_length resolution. -/
def resolveDiffusionSchedule (epsOpt : Option Nat) (blockLenOpt : Option Nat) :
    DiffusionScheduleFlag :=
  match blockLenOpt with
  | some bl =>
    if bl > 0 then .blockLength bl else .none
  | none =>
    match epsOpt with
    | some e => .eps e
    | none   => .none

def scheduleFlagNames : DiffusionScheduleFlag → List String
  | .none          => []
  | .blockLength _ => ["--diffusion-block-length"]
  | .eps _         => ["--diffusion-eps"]

/-- Theorem 3: `--diffusion-eps` and `--diffusion-block-length` are NEVER both emitted;
    when both are supplied (with `bl > 0`), `block-length` wins. -/
theorem diffusion_schedule_xor (epsOpt blockLenOpt : Option Nat) :
    ¬("--diffusion-eps" ∈ scheduleFlagNames (resolveDiffusionSchedule epsOpt blockLenOpt) ∧
      "--diffusion-block-length" ∈ scheduleFlagNames (resolveDiffusionSchedule epsOpt blockLenOpt)) := by
  cases blockLenOpt with
  | none =>
    cases epsOpt <;> simp [resolveDiffusionSchedule, scheduleFlagNames]
  | some bl =>
    by_cases h : bl > 0 <;> simp [resolveDiffusionSchedule, scheduleFlagNames, h]

theorem diffusion_schedule_prefers_block_length (e bl : Nat) (hPos : bl > 0) :
    resolveDiffusionSchedule (some e) (some bl) = .blockLength bl := by
  simp [resolveDiffusionSchedule, hPos]

/-! ## 3. `effective_load_mode` & `veto_unsafe_mlock` (lines 3973–4019) -/

/-- Minimum llama.cpp build with split `--load-mode` mlock support (`b10151`). -/
def minDistinctMlockBuild : Nat := 10151

structure LoadConfig where
  loadMode : LoadMode
  mlock : Bool
  noMmap : Bool
  deriving Repr, DecidableEq

/-- Exact mirror of `tuner.py:effective_load_mode`. -/
def effectiveLoadMode (cfg : LoadConfig) : Option LoadMode :=
  match cfg.loadMode with
  | .none      => some .none
  | .mmap      => some .mmap
  | .mlock     => some .mlock
  | .mmapMlock => some .mmapMlock
  | .dio       => some .dio
  | .auto =>
    if cfg.mlock then
      if cfg.noMmap then some .mlock else some .mmapMlock
    else if cfg.noMmap then
      some .none
    else
      none

def mlockUnsafeWithGpu (hasGpus forceMlock : Bool) (build : Option Nat) : Bool :=
  if !hasGpus || forceMlock then
    false
  else
    match build with
    | none   => true
    | some b => decide (b < minDistinctMlockBuild)

def vetoUnsafeMlock (cfg : LoadConfig) (hasGpus forceMlock : Bool)
    (build : Option Nat) : LoadConfig × Bool :=
  match effectiveLoadMode cfg with
  | some .mlock | some .mmapMlock =>
    if mlockUnsafeWithGpu hasGpus forceMlock build then
      ({ loadMode := .auto, mlock := false, noMmap := false }, true)
    else
      (cfg, false)
  | _ => (cfg, false)

/-- Theorem 4a: On a GPU system without `forceMlock` and with unknown or pre-b10151 build,
    `vetoUnsafeMlock` guarantees the resulting effective load mode is never locking. -/
theorem veto_mlock_safe (cfg : LoadConfig) (build : Option Nat)
    (hOld : match build with | none => True | some b => b < minDistinctMlockBuild) :
    effectiveLoadMode (vetoUnsafeMlock cfg true false build).1 ≠ some .mlock ∧
    effectiveLoadMode (vetoUnsafeMlock cfg true false build).1 ≠ some .mmapMlock := by
  have hUnsafe : mlockUnsafeWithGpu true false build = true := by
    cases build with
    | none => rfl
    | some b =>
      simp only [mlockUnsafeWithGpu, Bool.not_true, Bool.false_or, Bool.false_eq_true,
        ↓reduceIte, decide_eq_true_eq]
      exact hOld
  unfold vetoUnsafeMlock
  cases hEff : effectiveLoadMode cfg with
  | none =>
    simp [hEff]
  | some m =>
    cases m with
    | mlock =>
      simp [hUnsafe, effectiveLoadMode]
    | mmapMlock =>
      simp [hUnsafe, effectiveLoadMode]
    | auto =>
      simp [hEff]
    | none =>
      simp [hEff]
    | mmap =>
      simp [hEff]
    | dio =>
      simp [hEff]

/-- Theorem 4b: Explicit `forceMlock = true` is never vetoed. -/
theorem veto_mlock_respects_force (cfg : LoadConfig) (hasGpus : Bool) (build : Option Nat) :
    vetoUnsafeMlock cfg hasGpus true build = (cfg, false) := by
  have hSafe : mlockUnsafeWithGpu hasGpus true build = false := by
    cases hasGpus <;> rfl
  unfold vetoUnsafeMlock
  cases effectiveLoadMode cfg with
  | none => rfl
  | some m => cases m <;> simp [hSafe]

/-! ## 4. Adaptive-memory command override consistency (lines 6961–6976) -/

structure LaunchOptions where
  adaptiveMemory : Bool
  disableVision : Bool
  disableDraft : Bool
  batch : Nat
  ubatch : Nat
  loadMode : LoadMode
  noMmap : Bool
  mlock : Bool
  hasMmproj : Bool
  hasDraft : Bool
  enableSpeculative : Bool
  enableNgram : Bool
  planPromptCacheMib : Nat
  callerPromptCacheMib : Nat
  deriving Repr, DecidableEq

/-- Exact mirror of `tuner.py:build_command` lines 6961–6976. -/
def normalizeAdaptiveLaunch (opts : LaunchOptions) : LaunchOptions :=
  if opts.adaptiveMemory then
    { opts with
      batch := min opts.batch 256
      ubatch := min opts.ubatch 128
      loadMode := .none
      noMmap := true
      mlock := false
      callerPromptCacheMib := opts.planPromptCacheMib
      hasMmproj := if opts.disableVision then false else opts.hasMmproj
      hasDraft := if opts.disableDraft then false else opts.hasDraft
      enableSpeculative := if opts.disableDraft then false else opts.enableSpeculative
      enableNgram := if opts.disableDraft then false else opts.enableNgram }
  else
    opts

/-- Theorem 5: When `adaptiveMemory = true`, command normalization unconditionally enforces
    bounded batches, non-mmap streaming, plan prompt-cache authority, and disabled vision/draft. -/
theorem adaptive_command_overrides_consistent (opts : LaunchOptions)
    (hAdap : opts.adaptiveMemory = true) :
    (normalizeAdaptiveLaunch opts).batch ≤ 256 ∧
    (normalizeAdaptiveLaunch opts).ubatch ≤ 128 ∧
    (normalizeAdaptiveLaunch opts).loadMode = .none ∧
    (normalizeAdaptiveLaunch opts).noMmap = true ∧
    (normalizeAdaptiveLaunch opts).mlock = false ∧
    (normalizeAdaptiveLaunch opts).callerPromptCacheMib = opts.planPromptCacheMib ∧
    (opts.disableVision = true → (normalizeAdaptiveLaunch opts).hasMmproj = false) ∧
    (opts.disableDraft = true →
      (normalizeAdaptiveLaunch opts).hasDraft = false ∧
      (normalizeAdaptiveLaunch opts).enableSpeculative = false ∧
      (normalizeAdaptiveLaunch opts).enableNgram = false) := by
  simp only [normalizeAdaptiveLaunch, hAdap, ↓reduceIte]
  refine ⟨Nat.min_le_right _ _, Nat.min_le_right _ _, trivial, trivial, trivial, trivial, ?_, ?_⟩
  · intro hv; simp [hv]
  · intro hd; simp [hd]

/-! ## 5. Multi-GPU external drafter placement guard (lines 7291–7318) -/

def validateMultiGpuExternalDraft (useExternal hasTensorSplit hasDraftDevice : Bool)
    (sharesOutputTensor : Bool) (mainGpu outputDevice : Option Nat) : Bool :=
  if !useExternal then
    true
  else if hasTensorSplit && sharesOutputTensor && mainGpu ≠ outputDevice then
    false
  else if hasTensorSplit && !hasDraftDevice then
    false
  else
    true

/-- Theorem 6: An external drafter on a multi-GPU tensor-split plan without an explicit
    `draft_device` pin is ALWAYS rejected. -/
theorem multi_gpu_external_draft_requires_device (sharesOutput : Bool)
    (mainGpu outputDevice : Option Nat) :
    validateMultiGpuExternalDraft true true false sharesOutput mainGpu outputDevice = false := by
  unfold validateMultiGpuExternalDraft
  split
  · rename_i h; simp at h
  · split
    · rfl
    · simp

/-! ## 6. MoE Cache CLI emission & capability gating (`build_command` / `_adapt_moe_cache_for_binary`) -/

/-- Exact mirror of MoE cache CLI flag emission (flag names only). -/
def emitMoeCacheFlagNames (deviceMib hostMib cpuShareBps : Nat)
    (supportsDevice supportsHost supportsCpuShare : Bool) : List String :=
  if !supportsDevice || deviceMib = 0 then
    []
  else
    ["--moe-cache-mib"] ++
    (if supportsHost && decide (hostMib > 0) then ["--moe-cache-host-mib"] else []) ++
    (if supportsCpuShare && decide (cpuShareBps > 0) then ["--moe-cache-cpu-share"] else [])

/-- Theorem 7: `--moe-cache-host-mib` is NEVER emitted without `--moe-cache-mib`
    (prevents upstream PR #33248 `common/arg.cpp` startup crash). -/
theorem moe_cache_host_never_without_device (deviceMib hostMib cpuShareBps : Nat)
    (supportsDevice supportsHost supportsCpuShare : Bool)
    (hHost : "--moe-cache-host-mib" ∈
      emitMoeCacheFlagNames deviceMib hostMib cpuShareBps
        supportsDevice supportsHost supportsCpuShare) :
    "--moe-cache-mib" ∈
      emitMoeCacheFlagNames deviceMib hostMib cpuShareBps
        supportsDevice supportsHost supportsCpuShare := by
  unfold emitMoeCacheFlagNames at hHost ⊢
  split at hHost
  · simp at hHost
  · rename_i hne
    simp [hne]

/-- Theorem 8: Unsupported binaries NEVER receive `--moe-cache-mib` or `--moe-cache-host-mib`. -/
theorem moe_cache_respects_binary_capabilities (deviceMib hostMib cpuShareBps : Nat)
    (supportsDevice supportsHost supportsCpuShare : Bool) :
    (supportsDevice = false →
      emitMoeCacheFlagNames deviceMib hostMib cpuShareBps false supportsHost supportsCpuShare = []) ∧
    (supportsHost = false →
      "--moe-cache-host-mib" ∉
        emitMoeCacheFlagNames deviceMib hostMib cpuShareBps
          supportsDevice false supportsCpuShare) := by
  constructor
  · intro _
    simp [emitMoeCacheFlagNames]
  · intro _
    unfold emitMoeCacheFlagNames
    split
    · simp
    · simp only [Bool.false_and, Bool.false_eq_true, ↓reduceIte, List.append_nil]
      split <;> decide

/-- Theorem 9: `--moe-cache-cpu-share` is NEVER emitted without both `--moe-cache-mib`
    and binary support. -/
theorem moe_cache_cpu_share_requires_device_and_support (deviceMib hostMib cpuShareBps : Nat)
    (supportsDevice supportsHost supportsCpuShare : Bool)
    (hShare : "--moe-cache-cpu-share" ∈
      emitMoeCacheFlagNames deviceMib hostMib cpuShareBps
        supportsDevice supportsHost supportsCpuShare) :
    supportsCpuShare = true ∧
    "--moe-cache-mib" ∈
      emitMoeCacheFlagNames deviceMib hostMib cpuShareBps
        supportsDevice supportsHost supportsCpuShare := by
  unfold emitMoeCacheFlagNames at hShare ⊢
  split at hShare
  · simp at hShare
  · rename_i hne
    constructor
    · cases supportsCpuShare with
      | true => rfl
      | false =>
        simp only [Bool.false_and, Bool.false_eq_true, ↓reduceIte, List.append_nil] at hShare
        split at hShare <;> simp at hShare
    · simp [hne]

/-! ## 7. Q2 KV Backend & Capability Gate (`resolve_q2_kv_capability`) -/

inductive BackendKind where
  | cpu
  | vulkan
  | cuda
  | hip
  | metal
  | sycl
  | unknown
  deriving Repr, DecidableEq, BEq

/-- Exact mirror of `tuner.py` automatic Q2 KV fallback eligibility gate. -/
def q2AutoEligible (backend : BackendKind) (binarySupportsQ2 flashAttn headDims64Aligned : Bool)
    (experimentalOptIn isTurbo : Bool) : Bool :=
  (decide (backend = .cpu) || decide (backend = .vulkan)) &&
  binarySupportsQ2 &&
  flashAttn &&
  headDims64Aligned &&
  experimentalOptIn &&
  !isTurbo

/-- Theorem 10: CUDA, HIP, Metal, SYCL, and unknown backends NEVER auto-select Q2 KV. -/
theorem q2_auto_blocks_unsupported_backends (backend : BackendKind)
    (binarySupportsQ2 flashAttn headDims64Aligned experimentalOptIn isTurbo : Bool)
    (hNotCpu : backend ≠ .cpu) (hNotVk : backend ≠ .vulkan) :
    q2AutoEligible backend binarySupportsQ2 flashAttn headDims64Aligned
      experimentalOptIn isTurbo = false := by
  cases backend <;> simp_all [q2AutoEligible]

/-- Theorem 11: Automatic Q2 KV selection requires verified binary support, Flash Attention,
    64-element head alignment (`QK2_1 = 64`), explicit opt-in, and CPU/Vulkan backend. -/
theorem q2_auto_requires_all_safety_gates (backend : BackendKind)
    (binarySupportsQ2 flashAttn headDims64Aligned experimentalOptIn isTurbo : Bool)
    (hOk : q2AutoEligible backend binarySupportsQ2 flashAttn headDims64Aligned
             experimentalOptIn isTurbo = true) :
    (backend = .cpu ∨ backend = .vulkan) ∧
    binarySupportsQ2 = true ∧
    flashAttn = true ∧
    headDims64Aligned = true ∧
    experimentalOptIn = true ∧
    isTurbo = false := by
  unfold q2AutoEligible at hOk
  cases backend <;> cases binarySupportsQ2 <;> cases flashAttn <;>
    cases headDims64Aligned <;> cases experimentalOptIn <;> cases isTurbo <;>
    simp_all

/-! ## 8. Multi-server loading reservation (no double-counting of ready servers) -/

structure RunningServerMem where
  ready : Bool
  plannedMib : Nat
  deriving Repr, DecidableEq

/-- Sum of planned memory for servers that are STILL loading (`ready = false`). -/
def pendingLoadingMib : List RunningServerMem → Nat
  | [] => 0
  | s :: rest => (if s.ready then 0 else s.plannedMib) + pendingLoadingMib rest

/-- Effective free memory after subtracting only in-flight loading servers (saturating at 0). -/
def effectiveFreeAfterLoading (osFreeMib : Nat) (servers : List RunningServerMem) : Nat :=
  osFreeMib - pendingLoadingMib servers

/-- Theorem 12: Already-ready servers are NEVER double-counted against OS free memory,
    and effective free memory never exceeds `osFreeMib`. -/
theorem loading_reservation_no_double_count_and_bounded
    (osFreeMib : Nat) (servers : List RunningServerMem) (readyMib : Nat) :
    effectiveFreeAfterLoading osFreeMib ({ ready := true, plannedMib := readyMib } :: servers) =
      effectiveFreeAfterLoading osFreeMib servers ∧
    effectiveFreeAfterLoading osFreeMib servers ≤ osFreeMib := by
  constructor
  · simp [effectiveFreeAfterLoading, pendingLoadingMib]
  · unfold effectiveFreeAfterLoading
    exact Nat.sub_le _ _

end AutoTunerFormal.CommandInvariants
