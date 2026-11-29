import AutoTunerFormal.Basic

/-!
# AutoTunerFormal.AdaptiveMemory

Formal specification and verification of `adaptive_memory.py` (lines 11–142):
- `eligible` — hardware/model eligibility gate for the bounded Vulkan fallback.
- `fits` — exact two-pool RAM/VRAM budget check in milli-GiB (`1 GiB = 1000`).
- `plan` — 4-stage bounded fallback exploration (`Fin 4`), parametric over an
  abstract `compute : Fin 4 → Option CandidateCfg`.

Proved properties:
1. `plan_sound_fits` — every returned configuration satisfies `fits`.
2. `plan_enforces_bounds` — `adaptiveMemory = true`, `batch ≤ 256`, `ubatch ≤ 128`.
3. `plan_windows_streams_without_mmap` — Windows without `forceMlock` streams via `loadMode = .none`.
4. `plan_degradation_order` — `disableVision = true → disableDraft = true`.
5. `plan_vision_flag_requires_mmproj` — `hasMmproj = false → disableVision = false`.
6. `plan_maximizes_ctx` — returned `ctx` is maximal across all fitting stages.
7. `plan_tiebreak_prefers_lower_stage` — ties on max `ctx` keep the earliest stage (most features).
8. `plan_none_iff_all_fail` — `plan = none` iff no stage produces a fitting config.
-/

namespace AutoTunerFormal.AdaptiveMemory

/-- Normalized load modes supported by `TunedConfig`. -/
inductive LoadMode where
  | auto
  | none
  | mmap
  | mlock
  | mmapMlock
  | dio
  deriving Repr, DecidableEq, BEq

/-- Memory sizes in milli-GiB (`1.0 GiB = 1000`, so `0.6 GiB = 600` is exact). -/
structure SystemFreeMem where
  freeRamMgb : Nat
  freeVramMgb : Nat
  deriving Repr, DecidableEq

/-- Effective RAM/VRAM safety bands in milli-GiB. -/
structure SafetyBands where
  ramSafetyMgb : Nat
  moeVramSafetyMgb : Nat
  denseVramSafetyMgb : Nat
  deriving Repr, DecidableEq

/-- Candidate configuration fields relevant to `adaptive_memory.fits` and `plan`. -/
structure CandidateCfg where
  hostModelRamMgb : Nat
  mappedResidentMgb : Nat
  visionRamMgb : Nat
  promptCacheRamMgb : Nat
  kvRamMgb : Nat
  runtimeRamOverheadMgb : Nat
  recurrentRamMgb : Nat
  moeCacheHostRamMgb : Nat := 0
  deviceModelVramMgb : Nat
  visionVramMgb : Nat
  draftVramMgb : Nat
  draftKvVramMgb : Nat := 0
  moeCacheVramMgb : Nat := 0
  kvVramMgb : Nat
  recurrentVramMgb : Nat
  runtimeVramOverheadMgb : Nat
  batchVramOverheadMgb : Nat
  nParallel : Nat
  hasNCpuMoe : Bool
  ctx : Nat
  batch : Nat
  ubatch : Nat
  adaptiveMemory : Bool := false
  disableVision : Bool := false
  disableDraft : Bool := false
  loadMode : LoadMode := .auto
  noMmap : Bool := false
  mlock : Bool := false
  stage : Nat := 0
  deriving Repr, DecidableEq

/-- Inputs for `adaptive_memory.eligible`. -/
structure EligibilityInput where
  isWindows : Bool
  gpuCount : Nat
  hasUnifiedMemory : Bool
  isVulkanGpu0 : Bool
  totalVramMgb : Nat
  totalRamMgb : Nat
  placementSizeMgb : Nat
  freeVramMgb : Nat
  readLazySizeBytes : Nat
  nLayers : Nat
  expertSpans : Option (List Nat)
  modelSizeBytes : Nat
  isExcludedArch : Bool
  deriving Repr, DecidableEq

/-- Exact mirror of `adaptive_memory.eligible`. -/
def eligible (e : EligibilityInput) : Bool :=
  match e.expertSpans with
  | none => false
  | some spans =>
    e.isWindows &&
    decide (e.gpuCount = 1) &&
    !e.hasUnifiedMemory &&
    e.isVulkanGpu0 &&
    decide (e.totalVramMgb ≤ 12000) &&
    decide (e.totalRamMgb ≤ 32000) &&
    decide (e.placementSizeMgb > e.freeVramMgb) &&
    decide (e.readLazySizeBytes = 0) &&
    decide (spans.length = e.nLayers) &&
    decide (0 < listSum spans) &&
    decide (listSum spans ≤ e.modelSizeBytes) &&
    !e.isExcludedArch

/-- Total host RAM demand in milli-GiB (mirrors `adaptive_memory.fits`). -/
def hostDemandMgb (cfg : CandidateCfg) (safety : SafetyBands) : Nat :=
  cfg.hostModelRamMgb +
  cfg.moeCacheHostRamMgb +
  cfg.mappedResidentMgb +
  cfg.visionRamMgb +
  cfg.promptCacheRamMgb +
  cfg.kvRamMgb +
  cfg.runtimeRamOverheadMgb +
  cfg.recurrentRamMgb +
  safety.ramSafetyMgb

/-- Total device VRAM demand in milli-GiB (`0.6 * n_parallel` = `600 * nParallel`). -/
def deviceDemandMgb (cfg : CandidateCfg) (safety : SafetyBands) : Nat :=
  cfg.deviceModelVramMgb +
  cfg.moeCacheVramMgb +
  cfg.visionVramMgb +
  cfg.draftVramMgb +
  cfg.draftKvVramMgb +
  cfg.kvVramMgb +
  cfg.recurrentVramMgb +
  cfg.runtimeVramOverheadMgb +
  600 * cfg.nParallel +
  cfg.batchVramOverheadMgb +
  (if cfg.hasNCpuMoe then safety.moeVramSafetyMgb else safety.denseVramSafetyMgb)

/-- Exact mirror of `adaptive_memory.fits` in milli-GiB. -/
def fits (cfg : CandidateCfg) (sys : SystemFreeMem) (safety : SafetyBands) : Bool :=
  decide (hostDemandMgb cfg safety ≤ sys.freeRamMgb ∧
          deviceDemandMgb cfg safety ≤ sys.freeVramMgb)

/-- Post-processing applied to a fitting stage candidate in `adaptive_memory.plan`. -/
def applyStagePost (stage : Fin 4) (hasMmproj isWindows forceMlock : Bool)
    (cfg : CandidateCfg) : CandidateCfg :=
  if isWindows && !forceMlock then
    { cfg with
      adaptiveMemory := true
      disableVision := decide (stage.val ≥ 3) && hasMmproj
      disableDraft := decide (stage.val ≥ 2)
      batch := min cfg.batch 256
      ubatch := min cfg.ubatch 128
      loadMode := .none
      noMmap := true
      mlock := false
      stage := stage.val }
  else
    { cfg with
      adaptiveMemory := true
      disableVision := decide (stage.val ≥ 3) && hasMmproj
      disableDraft := decide (stage.val ≥ 2)
      batch := min cfg.batch 256
      ubatch := min cfg.ubatch 128
      stage := stage.val }

/-- Evaluate a single stage: returns `some (postprocessed)` iff `compute stage`
    succeeds and `fits`. -/
def evalStage (compute : Fin 4 → Option CandidateCfg) (sys : SystemFreeMem)
    (safety : SafetyBands) (hasMmproj isWindows forceMlock : Bool)
    (s : Fin 4) : Option CandidateCfg :=
  match compute s with
  | none => none
  | some cfg =>
    if fits cfg sys safety then
      some (applyStagePost s hasMmproj isWindows forceMlock cfg)
    else
      none

/-- Left-biased maximum by `ctx`, matching Python's `max(candidates, key=lambda c: c.ctx)`:
    keep `best` on ties so earlier stages (more features) win. -/
def pickBetter (best : Option CandidateCfg) (cand : Option CandidateCfg) : Option CandidateCfg :=
  match best, cand with
  | none, c => c
  | some b, none => some b
  | some b, some c => if c.ctx > b.ctx then some c else some b

/-- Full 4-stage bounded fallback planner (mirrors `adaptive_memory.plan`). -/
def plan (compute : Fin 4 → Option CandidateCfg) (sys : SystemFreeMem)
    (safety : SafetyBands) (hasMmproj isWindows forceMlock : Bool) : Option CandidateCfg :=
  pickBetter
    (pickBetter
      (pickBetter
        (evalStage compute sys safety hasMmproj isWindows forceMlock 0)
        (evalStage compute sys safety hasMmproj isWindows forceMlock 1))
      (evalStage compute sys safety hasMmproj isWindows forceMlock 2))
    (evalStage compute sys safety hasMmproj isWindows forceMlock 3)

/-! ## Helper Lemmas -/

private theorem fits_applyStagePost (s : Fin 4) (hasMmproj isWindows forceMlock : Bool)
    (cfg : CandidateCfg) (sys : SystemFreeMem) (safety : SafetyBands) :
    fits (applyStagePost s hasMmproj isWindows forceMlock cfg) sys safety =
    fits cfg sys safety := by
  unfold applyStagePost
  split <;> rfl

private theorem ctx_applyStagePost (s : Fin 4) (hasMmproj isWindows forceMlock : Bool)
    (cfg : CandidateCfg) :
    (applyStagePost s hasMmproj isWindows forceMlock cfg).ctx = cfg.ctx := by
  unfold applyStagePost
  split <;> rfl

private theorem stage_applyStagePost (s : Fin 4) (hasMmproj isWindows forceMlock : Bool)
    (cfg : CandidateCfg) :
    (applyStagePost s hasMmproj isWindows forceMlock cfg).stage = s.val := by
  unfold applyStagePost
  split <;> rfl

private theorem evalStage_some_elim {compute : Fin 4 → Option CandidateCfg}
    {sys : SystemFreeMem} {safety : SafetyBands} {hasMmproj isWindows forceMlock : Bool}
    {s : Fin 4} {y : CandidateCfg}
    (h : evalStage compute sys safety hasMmproj isWindows forceMlock s = some y) :
    ∃ raw, compute s = some raw ∧ fits raw sys safety = true ∧
      y = applyStagePost s hasMmproj isWindows forceMlock raw := by
  unfold evalStage at h
  cases hc : compute s with
  | none => simp [hc] at h
  | some raw =>
    simp only [hc] at h
    cases hf : fits raw sys safety with
    | false => simp [hf] at h
    | true =>
      simp only [hf, ↓reduceIte] at h
      exact ⟨raw, rfl, hf, (Option.some.inj h).symm⟩

private theorem evalStage_none_iff {compute : Fin 4 → Option CandidateCfg}
    {sys : SystemFreeMem} {safety : SafetyBands} {hasMmproj isWindows forceMlock : Bool}
    (s : Fin 4) :
    evalStage compute sys safety hasMmproj isWindows forceMlock s = none ↔
    ∀ c, compute s = some c → fits c sys safety = false := by
  unfold evalStage
  cases hc : compute s with
  | none => simp
  | some c =>
    cases hf : fits c sys safety <;> simp

private theorem pickBetter_mem {a b : Option CandidateCfg} {cfg : CandidateCfg}
    (h : pickBetter a b = some cfg) :
    a = some cfg ∨ b = some cfg := by
  cases a with
  | none => right; simpa [pickBetter] using h
  | some x =>
    cases b with
    | none => left; simpa [pickBetter] using h
    | some y =>
      simp only [pickBetter] at h
      split at h
      · right; exact h
      · left; exact h

private theorem pickBetter_none_iff (a b : Option CandidateCfg) :
    pickBetter a b = none ↔ a = none ∧ b = none := by
  cases a <;> cases b <;> simp [pickBetter]
  split <;> simp

private theorem pickBetter_spec (a b : Option CandidateCfg) (cfg : CandidateCfg)
    (h : pickBetter a b = some cfg) :
    (∀ x, a = some x → x.ctx ≤ cfg.ctx) ∧
    (∀ y, b = some y → y.ctx ≤ cfg.ctx) ∧
    (∀ x, a = some x → cfg.ctx = x.ctx → cfg = x) := by
  cases a with
  | none =>
    cases b with
    | none => simp [pickBetter] at h
    | some y =>
      simp only [pickBetter] at h
      cases Option.some.inj h
      refine ⟨(by intro _ h'; cases h'), ?_, (by intro _ h'; cases h')⟩
      intro y' hy'; cases hy'; exact Nat.le_refl _
  | some x =>
    cases b with
    | none =>
      simp only [pickBetter] at h
      cases Option.some.inj h
      refine ⟨?_, (by intro _ h'; cases h'), ?_⟩
      · intro x' hx'; cases hx'; exact Nat.le_refl _
      · intro x' hx' _; cases hx'; rfl
    | some y =>
      simp only [pickBetter] at h
      split at h
      · rename_i hgt
        cases Option.some.inj h
        refine ⟨?_, ?_, ?_⟩
        · intro x' hx'; cases hx'; omega
        · intro y' hy'; cases hy'; exact Nat.le_refl _
        · intro x' hx' heq; cases hx'; omega
      · rename_i hng
        cases Option.some.inj h
        refine ⟨?_, ?_, ?_⟩
        · intro x' hx'; cases hx'; exact Nat.le_refl _
        · intro y' hy'; cases hy'; omega
        · intro x' hx' _; cases hx'; rfl

private theorem pickBetter_some_of_left {a b : Option CandidateCfg} {x : CandidateCfg}
    (ha : a = some x) : ∃ cfg, pickBetter a b = some cfg := by
  subst ha
  cases b with
  | none => exact ⟨x, rfl⟩
  | some y =>
    simp only [pickBetter]
    split
    · exact ⟨y, rfl⟩
    · exact ⟨x, rfl⟩

private theorem pickBetter_some_of_right {a b : Option CandidateCfg} {y : CandidateCfg}
    (hb : b = some y) : ∃ cfg, pickBetter a b = some cfg := by
  subst hb
  cases a with
  | none => exact ⟨y, rfl⟩
  | some x =>
    simp only [pickBetter]
    split
    · exact ⟨y, rfl⟩
    · exact ⟨x, rfl⟩

private theorem plan_origin (compute : Fin 4 → Option CandidateCfg) (sys : SystemFreeMem)
    (safety : SafetyBands) (hasMmproj isWindows forceMlock : Bool) (cfg : CandidateCfg)
    (h : plan compute sys safety hasMmproj isWindows forceMlock = some cfg) :
    ∃ (s : Fin 4) (raw : CandidateCfg),
      compute s = some raw ∧
      fits raw sys safety = true ∧
      cfg = applyStagePost s hasMmproj isWindows forceMlock raw := by
  unfold plan at h
  rcases pickBetter_mem h with h012 | h3
  · rcases pickBetter_mem h012 with h01 | h2
    · rcases pickBetter_mem h01 with h0 | h1
      · obtain ⟨raw, hc, hf, heq⟩ := evalStage_some_elim h0
        exact ⟨0, raw, hc, hf, heq⟩
      · obtain ⟨raw, hc, hf, heq⟩ := evalStage_some_elim h1
        exact ⟨1, raw, hc, hf, heq⟩
    · obtain ⟨raw, hc, hf, heq⟩ := evalStage_some_elim h2
      exact ⟨2, raw, hc, hf, heq⟩
  · obtain ⟨raw, hc, hf, heq⟩ := evalStage_some_elim h3
    exact ⟨3, raw, hc, hf, heq⟩

private theorem fin4_cases (s : Fin 4) : s = 0 ∨ s = 1 ∨ s = 2 ∨ s = 3 := by
  rcases s with ⟨v, hv⟩
  match v, hv with
  | 0, _ => exact Or.inl rfl
  | 1, _ => exact Or.inr (Or.inl rfl)
  | 2, _ => exact Or.inr (Or.inr (Or.inl rfl))
  | 3, _ => exact Or.inr (Or.inr (Or.inr rfl))

/-! ## Main Public Theorems -/

/-- Theorem 1: Every configuration returned by `plan` fits both RAM and VRAM budgets. -/
theorem plan_sound_fits (compute : Fin 4 → Option CandidateCfg) (sys : SystemFreeMem)
    (safety : SafetyBands) (hasMmproj isWindows forceMlock : Bool) (cfg : CandidateCfg)
    (h : plan compute sys safety hasMmproj isWindows forceMlock = some cfg) :
    fits cfg sys safety = true := by
  obtain ⟨s, raw, _, hfits, rfl⟩ := plan_origin compute sys safety hasMmproj isWindows forceMlock cfg h
  rw [fits_applyStagePost]
  exact hfits

/-- Theorem 2: Every configuration returned by `plan` marks `adaptiveMemory = true`
    and caps `batch ≤ 256` and `ubatch ≤ 128`. -/
theorem plan_enforces_bounds (compute : Fin 4 → Option CandidateCfg) (sys : SystemFreeMem)
    (safety : SafetyBands) (hasMmproj isWindows forceMlock : Bool) (cfg : CandidateCfg)
    (h : plan compute sys safety hasMmproj isWindows forceMlock = some cfg) :
    cfg.adaptiveMemory = true ∧ cfg.batch ≤ 256 ∧ cfg.ubatch ≤ 128 := by
  obtain ⟨s, raw, _, _, rfl⟩ := plan_origin compute sys safety hasMmproj isWindows forceMlock cfg h
  unfold applyStagePost
  split <;> refine ⟨rfl, Nat.min_le_right _ _, Nat.min_le_right _ _⟩

/-- Theorem 3: On Windows without `forceMlock`, `plan` always disables mmap and mlock
    (`loadMode = .none`, `noMmap = true`, `mlock = false`). -/
theorem plan_windows_streams_without_mmap (compute : Fin 4 → Option CandidateCfg)
    (sys : SystemFreeMem) (safety : SafetyBands) (hasMmproj : Bool) (cfg : CandidateCfg)
    (h : plan compute sys safety hasMmproj true false = some cfg) :
    cfg.loadMode = .none ∧ cfg.noMmap = true ∧ cfg.mlock = false := by
  obtain ⟨s, raw, _, _, rfl⟩ := plan_origin compute sys safety hasMmproj true false cfg h
  simp [applyStagePost]

/-- Theorem 4: Ordered feature degradation — vision is never disabled unless
    drafting is also disabled (`stage ≥ 3 → stage ≥ 2`). -/
theorem plan_degradation_order (compute : Fin 4 → Option CandidateCfg) (sys : SystemFreeMem)
    (safety : SafetyBands) (hasMmproj isWindows forceMlock : Bool) (cfg : CandidateCfg)
    (h : plan compute sys safety hasMmproj isWindows forceMlock = some cfg)
    (hVis : cfg.disableVision = true) :
    cfg.disableDraft = true := by
  obtain ⟨s, raw, _, _, rfl⟩ := plan_origin compute sys safety hasMmproj isWindows forceMlock cfg h
  unfold applyStagePost at hVis ⊢
  by_cases hwin : (isWindows && !forceMlock) = true
  · simp only [hwin, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hVis ⊢
    omega
  · simp only [hwin, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hVis ⊢
    omega

/-- Theorem 5: If the model has no `mmproj`, `disableVision` is always `false`. -/
theorem plan_vision_flag_requires_mmproj (compute : Fin 4 → Option CandidateCfg)
    (sys : SystemFreeMem) (safety : SafetyBands) (isWindows forceMlock : Bool) (cfg : CandidateCfg)
    (h : plan compute sys safety false isWindows forceMlock = some cfg) :
    cfg.disableVision = false := by
  obtain ⟨s, raw, _, _, rfl⟩ := plan_origin compute sys safety false isWindows forceMlock cfg h
  unfold applyStagePost
  split <;> simp

/-- Theorem 6: Context maximality — `plan` achieves at least as much context as
    any fitting stage `s ∈ {0, 1, 2, 3}`. -/
theorem plan_maximizes_ctx (compute : Fin 4 → Option CandidateCfg) (sys : SystemFreeMem)
    (safety : SafetyBands) (hasMmproj isWindows forceMlock : Bool) (cfg : CandidateCfg)
    (h : plan compute sys safety hasMmproj isWindows forceMlock = some cfg) :
    ∀ (s : Fin 4) (c : CandidateCfg),
      compute s = some c → fits c sys safety = true → c.ctx ≤ cfg.ctx := by
  intro s c hcomp hfits
  have he : evalStage compute sys safety hasMmproj isWindows forceMlock s =
      some (applyStagePost s hasMmproj isWindows forceMlock c) := by
    simp [evalStage, hcomp, hfits]
  have hctx : (applyStagePost s hasMmproj isWindows forceMlock c).ctx = c.ctx :=
    ctx_applyStagePost s hasMmproj isWindows forceMlock c
  unfold plan at h
  rcases fin4_cases s with rfl | rfl | rfl | rfl
  · obtain ⟨a1, ha1⟩ := pickBetter_some_of_left
      (b := evalStage compute sys safety hasMmproj isWindows forceMlock 1) he
    obtain ⟨a2, ha2⟩ := pickBetter_some_of_left
      (b := evalStage compute sys safety hasMmproj isWindows forceMlock 2) ha1
    rw [ha2] at h
    have h1 := (pickBetter_spec _ _ _ ha1).1 _ he
    have h2 := (pickBetter_spec _ _ _ ha2).1 _ ha1
    have h3 := (pickBetter_spec _ _ _ h).1 _ rfl
    omega
  · obtain ⟨a1, ha1⟩ := pickBetter_some_of_right
      (a := evalStage compute sys safety hasMmproj isWindows forceMlock 0) he
    obtain ⟨a2, ha2⟩ := pickBetter_some_of_left
      (b := evalStage compute sys safety hasMmproj isWindows forceMlock 2) ha1
    rw [ha2] at h
    have h1 := (pickBetter_spec _ _ _ ha1).2.1 _ he
    have h2 := (pickBetter_spec _ _ _ ha2).1 _ ha1
    have h3 := (pickBetter_spec _ _ _ h).1 _ rfl
    omega
  · obtain ⟨a2, ha2⟩ := pickBetter_some_of_right
      (a := pickBetter (evalStage compute sys safety hasMmproj isWindows forceMlock 0)
        (evalStage compute sys safety hasMmproj isWindows forceMlock 1)) he
    rw [ha2] at h
    have h2 := (pickBetter_spec _ _ _ ha2).2.1 _ he
    have h3 := (pickBetter_spec _ _ _ h).1 _ rfl
    omega
  · have h3 := (pickBetter_spec _ _ _ h).2.1 _ he
    omega

/-- Theorem 7: Tie-breaking — if a fitting stage `s` achieves the same maximal `ctx`
    as `plan`'s result, `plan` chose a stage `≤ s.val` (retaining more requested features). -/
theorem plan_tiebreak_prefers_lower_stage (compute : Fin 4 → Option CandidateCfg)
    (sys : SystemFreeMem) (safety : SafetyBands) (hasMmproj isWindows forceMlock : Bool)
    (cfg : CandidateCfg)
    (h : plan compute sys safety hasMmproj isWindows forceMlock = some cfg) :
    ∀ (s : Fin 4) (c : CandidateCfg),
      compute s = some c → fits c sys safety = true → c.ctx = cfg.ctx →
      cfg.stage ≤ s.val := by
  intro s c hcomp hfits hctxEq
  have he : evalStage compute sys safety hasMmproj isWindows forceMlock s =
      some (applyStagePost s hasMmproj isWindows forceMlock c) := by
    simp [evalStage, hcomp, hfits]
  have hctx : (applyStagePost s hasMmproj isWindows forceMlock c).ctx = c.ctx :=
    ctx_applyStagePost s hasMmproj isWindows forceMlock c
  have hst : (applyStagePost s hasMmproj isWindows forceMlock c).stage = s.val :=
    stage_applyStagePost s hasMmproj isWindows forceMlock c
  obtain ⟨sw, rawW, _, _, hCfgEq⟩ := plan_origin compute sys safety hasMmproj isWindows forceMlock cfg h
  have hCfgStage : cfg.stage = sw.val := by
    rw [hCfgEq, stage_applyStagePost]
  unfold plan at h
  rcases fin4_cases s with rfl | rfl | rfl | rfl
  · obtain ⟨a1, ha1⟩ := pickBetter_some_of_left
      (b := evalStage compute sys safety hasMmproj isWindows forceMlock 1) he
    obtain ⟨a2, ha2⟩ := pickBetter_some_of_left
      (b := evalStage compute sys safety hasMmproj isWindows forceMlock 2) ha1
    rw [ha2] at h
    have h1 := (pickBetter_spec _ _ _ ha1).1 _ he
    have h2 := (pickBetter_spec _ _ _ ha2).1 _ ha1
    have h3 := (pickBetter_spec _ _ _ h).1 _ rfl
    have heq3 := (pickBetter_spec _ _ _ h).2.2 _ rfl (by omega)
    have heq2 := (pickBetter_spec _ _ _ ha2).2.2 _ ha1 (by omega)
    have heq1 := (pickBetter_spec _ _ _ ha1).2.2 _ he (by omega)
    rw [heq3, heq2, heq1, hst]
    exact Nat.le_refl _
  · obtain ⟨a1, ha1⟩ := pickBetter_some_of_right
      (a := evalStage compute sys safety hasMmproj isWindows forceMlock 0) he
    obtain ⟨a2, ha2⟩ := pickBetter_some_of_left
      (b := evalStage compute sys safety hasMmproj isWindows forceMlock 2) ha1
    rw [ha2] at h
    have h1 := (pickBetter_spec _ _ _ ha1).2.1 _ he
    have h2 := (pickBetter_spec _ _ _ ha2).1 _ ha1
    have h3 := (pickBetter_spec _ _ _ h).1 _ rfl
    have heq3 := (pickBetter_spec _ _ _ h).2.2 _ rfl (by omega)
    have heq2 := (pickBetter_spec _ _ _ ha2).2.2 _ ha1 (by omega)
    rw [heq3, heq2]
    rcases pickBetter_mem ha1 with h0 | h1eq
    · obtain ⟨_, _, _, h0eq⟩ := evalStage_some_elim h0
      rw [h0eq, stage_applyStagePost]; decide
    · rw [he] at h1eq
      rw [← Option.some.inj h1eq, hst]
      exact Nat.le_refl _
  · obtain ⟨a2, ha2⟩ := pickBetter_some_of_right
      (a := pickBetter (evalStage compute sys safety hasMmproj isWindows forceMlock 0)
        (evalStage compute sys safety hasMmproj isWindows forceMlock 1)) he
    rw [ha2] at h
    have h2 := (pickBetter_spec _ _ _ ha2).2.1 _ he
    have h3 := (pickBetter_spec _ _ _ h).1 _ rfl
    have heq3 := (pickBetter_spec _ _ _ h).2.2 _ rfl (by omega)
    rw [heq3]
    rcases pickBetter_mem ha2 with h01 | h2eq
    · rcases pickBetter_mem h01 with h0 | h1
      · obtain ⟨_, _, _, h0eq⟩ := evalStage_some_elim h0
        rw [h0eq, stage_applyStagePost]; decide
      · obtain ⟨_, _, _, h1eq⟩ := evalStage_some_elim h1
        rw [h1eq, stage_applyStagePost]; decide
    · rw [he] at h2eq
      rw [← Option.some.inj h2eq, hst]
      exact Nat.le_refl _
  · have hlt : sw.val < 4 := sw.isLt
    change cfg.stage ≤ 3
    omega

/-- Theorem 8: `plan` returns `none` if and only if no stage produces a fitting config. -/
theorem plan_none_iff_all_fail (compute : Fin 4 → Option CandidateCfg) (sys : SystemFreeMem)
    (safety : SafetyBands) (hasMmproj isWindows forceMlock : Bool) :
    plan compute sys safety hasMmproj isWindows forceMlock = none ↔
    ∀ (s : Fin 4) (c : CandidateCfg), compute s = some c → fits c sys safety = false := by
  unfold plan
  rw [pickBetter_none_iff, pickBetter_none_iff, pickBetter_none_iff]
  constructor
  · intro ⟨⟨⟨h0, h1⟩, h2⟩, h3⟩ s c hcomp
    rcases fin4_cases s with rfl | rfl | rfl | rfl
    · exact (evalStage_none_iff 0).mp h0 c hcomp
    · exact (evalStage_none_iff 1).mp h1 c hcomp
    · exact (evalStage_none_iff 2).mp h2 c hcomp
    · exact (evalStage_none_iff 3).mp h3 c hcomp
  · intro hall
    refine ⟨⟨⟨?_, ?_⟩, ?_⟩, ?_⟩
    · exact (evalStage_none_iff 0).mpr (hall 0)
    · exact (evalStage_none_iff 1).mpr (hall 1)
    · exact (evalStage_none_iff 2).mpr (hall 2)
    · exact (evalStage_none_iff 3).mpr (hall 3)

end AutoTunerFormal.AdaptiveMemory
