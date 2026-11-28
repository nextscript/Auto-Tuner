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

end AutoTunerFormal.CommandInvariants
