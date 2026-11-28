import AutoTunerFormal.Basic

/-!
# AutoTunerFormal.Offload

Formal specification and verification of:
- `tuner.py:_gpu_usable_cap_gb` (lines 3563–3600)
- `tuner.py:_decide_moe_offload` exact-experts placement (lines 3466–3492)
- `tuner.py:_decide_offload` two-pool dense placement (lines 3308–3363)

Note on historical non-exact MoE fallback (`tuner.py` lines 3510–3550):
When exact per-layer expert spans are absent, `_decide_moe_offload` intentionally
allows RAM overcommit warnings rather than hard refusal. The hard RAM/VRAM budget
theorems below therefore apply specifically to `moeExactPlacement` (and
`denseTwoPoolPlacement`), accurately reflecting the codebase's real contract.
-/

namespace AutoTunerFormal.Offload

/-! ## 1. Per-GPU usable VRAM cap (`_gpu_usable_cap_gb`) -/

/-- Exact MiB model of `tuner.py:_gpu_usable_cap_gb` (`1 GiB = 1024 MiB`).
    Primary reserves `min(2048, max(1024, 6% * total))`;
    Secondary reserves `min(3072, max(1536, 10% * total))` and returns 0 if usable < 2048. -/
def gpuHeadroomMib (totalMib : Nat) (isPrimary : Bool) : Nat :=
  if isPrimary then
    min 2048 (max 1024 (totalMib * 6 / 100))
  else
    min 3072 (max 1536 (totalMib * 10 / 100))

def gpuUsableCapMib (totalMib freeMib : Nat) (isPrimary : Bool) : Nat :=
  if !isPrimary ∧ min (totalMib - gpuHeadroomMib totalMib isPrimary) freeMib < 2048 then
    0
  else
    min (totalMib - gpuHeadroomMib totalMib isPrimary) freeMib

theorem gpuUsableCap_le_free (totalMib freeMib : Nat) (isPrimary : Bool) :
    gpuUsableCapMib totalMib freeMib isPrimary ≤ freeMib := by
  unfold gpuUsableCapMib
  split
  · exact Nat.zero_le _
  · exact Nat.min_le_right _ _

theorem gpuUsableCap_le_total_minus_floor (totalMib freeMib : Nat) (isPrimary : Bool) :
    gpuUsableCapMib totalMib freeMib isPrimary ≤
      totalMib - (if isPrimary then 1024 else 1536) := by
  cases isPrimary with
  | true =>
    unfold gpuUsableCapMib gpuHeadroomMib
    simp only [Bool.not_true, Bool.false_eq_true, false_and, ↓reduceIte]
    have h1 : min (totalMib - min 2048 (max 1024 (totalMib * 6 / 100))) freeMib ≤
        totalMib - min 2048 (max 1024 (totalMib * 6 / 100)) := Nat.min_le_left _ _
    omega
  | false =>
    unfold gpuUsableCapMib gpuHeadroomMib
    simp only [Bool.not_false, true_and, Bool.false_eq_true, ↓reduceIte]
    split
    · exact Nat.zero_le _
    · have h1 : min (totalMib - min 3072 (max 1536 (totalMib * 10 / 100))) freeMib ≤
          totalMib - min 3072 (max 1536 (totalMib * 10 / 100)) := Nat.min_le_left _ _
      omega

theorem gpuUsableCap_secondary_threshold (totalMib freeMib : Nat)
    (hSmall : min (totalMib - gpuHeadroomMib totalMib false) freeMib < 2048) :
    gpuUsableCapMib totalMib freeMib false = 0 := by
  unfold gpuUsableCapMib
  simp [hSmall]

/-! ## 2. MoE exact prefix placement (`_decide_moe_offload` exact_experts path) -/

structure MoeExactInput where
  modelSize : Nat
  freeVram : Nat
  freeRam : Nat
  vramSafety : Nat
  batchReserve : Nat
  headroomAbs : Nat
  rawKvReserve : Nat
  fixedCpu : Nat
  expertLayers : List Nat
  deriving Repr, DecidableEq

structure MoeExactChoice where
  nCpuMoe : Nat
  gpuUnits : Nat
  cpuUnits : Nat
  spare : Nat
  fullOffload : Bool
  deriving Repr, DecidableEq

/-- Prefix CPU footprint when moving the first `count` expert layers to CPU. -/
def moeCpuAt (inp : MoeExactInput) (count : Nat) : Nat :=
  inp.fixedCpu + listSum (inp.expertLayers.take count)

/-- GPU footprint when moving the first `count` expert layers to CPU. -/
def moeGpuAt (inp : MoeExactInput) (count : Nat) : Nat :=
  inp.modelSize - moeCpuAt inp count

/-- Remaining VRAM above safety + GPU weights + batch reserve. -/
def moeSpareAt (inp : MoeExactInput) (count : Nat) : Nat :=
  inp.freeVram - (inp.vramSafety + moeGpuAt inp count + inp.batchReserve)

/-- Feasibility condition matching `tuner.py` L3479 without underflow. -/
def moeIsFeasible (inp : MoeExactInput) (count : Nat) : Bool :=
  decide (count ≤ inp.expertLayers.length ∧
          moeCpuAt inp count ≤ inp.freeRam ∧
          inp.vramSafety + moeGpuAt inp count + inp.batchReserve + inp.headroomAbs ≤ inp.freeVram)

/-- Preferred condition matching `tuner.py` L3483: feasible AND `spare ≥ rawKvReserve`. -/
def moeIsPreferred (inp : MoeExactInput) (count : Nat) : Bool :=
  moeIsFeasible inp count && decide (moeSpareAt inp count ≥ inp.rawKvReserve)

def mkMoeChoice (inp : MoeExactInput) (count : Nat) : MoeExactChoice :=
  { nCpuMoe := count
    gpuUnits := moeGpuAt inp count
    cpuUnits := moeCpuAt inp count
    spare := moeSpareAt inp count
    fullOffload := decide (count = 0) }

/-- Find the smallest `c ∈ [0 .. n]` satisfying predicate `p`. -/
def findFirstNat (p : Nat → Bool) : Nat → Option Nat
  | 0 => if p 0 then some 0 else none
  | k + 1 =>
    match findFirstNat p k with
    | some c => some c
    | none => if p (k + 1) then some (k + 1) else none

/-- Find the `c ∈ [0 .. n]` maximizing `score` among `c` satisfying `p`
    (left-biased on ties, matching Python's `max(choices, key=...)`). -/
def findMaxByNat (p : Nat → Bool) (score : Nat → Nat) : Nat → Option Nat
  | 0 => if p 0 then some 0 else none
  | k + 1 =>
    match findMaxByNat p score k with
    | none => if p (k + 1) then some (k + 1) else none
    | some best =>
      if p (k + 1) && decide (score (k + 1) > score best) then
        some (k + 1)
      else
        some best

/-- Exact model of `tuner.py:_decide_moe_offload` lines 3466–3492. -/
def moeExactPlacement (inp : MoeExactInput) : Option MoeExactChoice :=
  match findFirstNat (moeIsPreferred inp) inp.expertLayers.length with
  | some c => some (mkMoeChoice inp c)
  | none =>
    match findMaxByNat (moeIsFeasible inp) (moeSpareAt inp) inp.expertLayers.length with
    | some c => some (mkMoeChoice inp c)
    | none => none

/-! ### Helper lemmas for `findFirstNat` and `findMaxByNat` -/

private theorem findFirstNat_none (p : Nat → Bool) :
    ∀ (n : Nat), findFirstNat p n = none → ∀ k, k ≤ n → p k = false
  | 0, h, k, hk => by
    have hk0 : k = 0 := by omega
    subst hk0
    unfold findFirstNat at h
    cases hp : p 0 with
    | false => rfl
    | true => simp [hp] at h
  | n + 1, h, k, hk => by
    unfold findFirstNat at h
    cases hf : findFirstNat p n with
    | some _ => simp [hf] at h
    | none =>
      simp only [hf] at h
      by_cases hkn : k ≤ n
      · exact findFirstNat_none p n hf k hkn
      · have hkeq : k = n + 1 := by omega
        subst hkeq
        cases hp : p (n + 1) with
        | false => rfl
        | true => simp [hp] at h

private theorem findFirstNat_some (p : Nat → Bool) :
    ∀ (n c : Nat), findFirstNat p n = some c →
      c ≤ n ∧ p c = true ∧ ∀ k, k < c → p k = false
  | 0, c, h => by
    unfold findFirstNat at h
    cases hp : p 0 with
    | false => simp [hp] at h
    | true =>
      simp only [hp, ↓reduceIte] at h
      have hc := Option.some.inj h
      subst hc
      exact ⟨Nat.le_refl 0, hp, fun k hk => by omega⟩
  | n + 1, c, h => by
    unfold findFirstNat at h
    cases hf : findFirstNat p n with
    | some c0 =>
      simp only [hf] at h
      have heq := Option.some.inj h
      subst heq
      have ⟨hle, hp, hlt⟩ := findFirstNat_some p n c0 hf
      exact ⟨by omega, hp, hlt⟩
    | none =>
      simp only [hf] at h
      cases hp : p (n + 1) with
      | false => simp [hp] at h
      | true =>
        simp only [hp, ↓reduceIte] at h
        have heq := Option.some.inj h
        subst heq
        refine ⟨Nat.le_refl _, hp, ?_⟩
        intro k hk
        exact findFirstNat_none p n hf k (by omega)

private theorem findMaxByNat_none (p : Nat → Bool) (score : Nat → Nat) :
    ∀ (n : Nat), findMaxByNat p score n = none → ∀ k, k ≤ n → p k = false
  | 0, h, k, hk => by
    have hk0 : k = 0 := by omega
    subst hk0
    unfold findMaxByNat at h
    cases hp : p 0 with
    | false => rfl
    | true => simp [hp] at h
  | n + 1, h, k, hk => by
    unfold findMaxByNat at h
    cases hf : findMaxByNat p score n with
    | some best =>
      simp only [hf] at h
      cases hc : (p (n + 1) && decide (score (n + 1) > score best)) <;> simp [hc] at h
    | none =>
      simp only [hf] at h
      by_cases hkn : k ≤ n
      · exact findMaxByNat_none p score n hf k hkn
      · have hkeq : k = n + 1 := by omega
        subst hkeq
        cases hp : p (n + 1) with
        | false => rfl
        | true => simp [hp] at h

private theorem findMaxByNat_some (p : Nat → Bool) (score : Nat → Nat) :
    ∀ (n c : Nat), findMaxByNat p score n = some c →
      c ≤ n ∧ p c = true ∧ ∀ k, k ≤ n → p k = true → score k ≤ score c
  | 0, c, h => by
    unfold findMaxByNat at h
    cases hp : p 0 with
    | false => simp [hp] at h
    | true =>
      simp only [hp, ↓reduceIte] at h
      have hc := Option.some.inj h
      subst hc
      refine ⟨Nat.le_refl 0, hp, ?_⟩
      intro k hk _
      have hk0 : k = 0 := by omega
      subst hk0
      exact Nat.le_refl _
  | n + 1, c, h => by
    unfold findMaxByNat at h
    cases hf : findMaxByNat p score n with
    | none =>
      simp only [hf] at h
      cases hp : p (n + 1) with
      | false => simp [hp] at h
      | true =>
        simp only [hp, ↓reduceIte] at h
        have hc := Option.some.inj h
        subst hc
        refine ⟨Nat.le_refl _, hp, ?_⟩
        intro k hk hpk
        by_cases hkn : k ≤ n
        · have hfalse := findMaxByNat_none p score n hf k hkn
          rw [hfalse] at hpk; cases hpk
        · have hkeq : k = n + 1 := by omega
          subst hkeq
          exact Nat.le_refl _
    | some best =>
      simp only [hf] at h
      have ⟨hle, hpBest, hmax⟩ := findMaxByNat_some p score n best hf
      cases hcond : (p (n + 1) && decide (score (n + 1) > score best)) with
      | true =>
        simp only [hcond, ↓reduceIte] at h
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
        have hc := Option.some.inj h
        subst hc
        refine ⟨Nat.le_refl _, hcond.1, ?_⟩
        intro k hk hpk
        by_cases hkn : k ≤ n
        · have hle' := hmax k hkn hpk
          omega
        · have hkeq : k = n + 1 := by omega
          subst hkeq
          exact Nat.le_refl _
      | false =>
        simp only [hcond, Bool.false_eq_true, ↓reduceIte] at h
        have hc := Option.some.inj h
        subst hc
        refine ⟨by omega, hpBest, ?_⟩
        intro k hk hpk
        by_cases hkn : k ≤ n
        · exact hmax k hkn hpk
        · have hkeq : k = n + 1 := by omega
          subst hkeq
          simp only [hpk, Bool.true_and, decide_eq_false_iff_not] at hcond
          omega

/-! ### Main MoE Exact Placement Theorems -/

private theorem moeExact_origin (inp : MoeExactInput) (res : MoeExactChoice)
    (h : moeExactPlacement inp = some res) :
    res = mkMoeChoice inp res.nCpuMoe ∧
    moeIsFeasible inp res.nCpuMoe = true := by
  unfold moeExactPlacement at h
  cases hf1 : findFirstNat (moeIsPreferred inp) inp.expertLayers.length with
  | some c =>
    simp only [hf1] at h
    have hres := Option.some.inj h
    subst hres
    have ⟨_, hpref, _⟩ := findFirstNat_some (moeIsPreferred inp) inp.expertLayers.length c hf1
    unfold moeIsPreferred at hpref
    simp only [Bool.and_eq_true] at hpref
    exact ⟨rfl, hpref.1⟩
  | none =>
    simp only [hf1] at h
    cases hf2 : findMaxByNat (moeIsFeasible inp) (moeSpareAt inp) inp.expertLayers.length with
    | none => simp [hf2] at h
    | some c =>
      simp only [hf2] at h
      have hres := Option.some.inj h
      subst hres
      have ⟨_, hfeas, _⟩ := findMaxByNat_some (moeIsFeasible inp) (moeSpareAt inp)
        inp.expertLayers.length c hf2
      exact ⟨rfl, hfeas⟩

/-- Theorem 1: Valid layer bounds and `fullOffload ↔ nCpuMoe = 0`. -/
theorem moeExact_bounds (inp : MoeExactInput) (res : MoeExactChoice)
    (h : moeExactPlacement inp = some res) :
    res.nCpuMoe ≤ inp.expertLayers.length ∧ (res.fullOffload = true ↔ res.nCpuMoe = 0) := by
  obtain ⟨heq, hfeas⟩ := moeExact_origin inp res h
  unfold moeIsFeasible at hfeas
  simp only [decide_eq_true_eq] at hfeas
  refine ⟨hfeas.1, ?_⟩
  rw [heq]
  simp [mkMoeChoice]

/-- Theorem 2: Mass conservation (`gpuUnits + cpuUnits = modelSize`) when fixed CPU +
    total movable expert weights do not exceed `modelSize`. -/
theorem moeExact_mass_conservation (inp : MoeExactInput) (res : MoeExactChoice)
    (hValid : inp.fixedCpu + listSum inp.expertLayers ≤ inp.modelSize)
    (h : moeExactPlacement inp = some res) :
    res.gpuUnits + res.cpuUnits = inp.modelSize := by
  obtain ⟨heq, _⟩ := moeExact_origin inp res h
  rw [heq]
  simp only [mkMoeChoice, moeGpuAt, moeCpuAt]
  have htake : listSum (inp.expertLayers.take res.nCpuMoe) ≤ listSum inp.expertLayers := by
    have := listSum_take_add_drop inp.expertLayers res.nCpuMoe
    omega
  omega

/-- Theorem 3: Hard RAM and VRAM budget soundness for every returned plan. -/
theorem moeExact_budget_sound (inp : MoeExactInput) (res : MoeExactChoice)
    (h : moeExactPlacement inp = some res) :
    res.cpuUnits ≤ inp.freeRam ∧
    inp.vramSafety + res.gpuUnits + inp.batchReserve + inp.headroomAbs ≤ inp.freeVram := by
  obtain ⟨heq, hfeas⟩ := moeExact_origin inp res h
  unfold moeIsFeasible at hfeas
  simp only [decide_eq_true_eq] at hfeas
  rw [heq]
  exact ⟨hfeas.2.1, hfeas.2.2⟩

/-- Theorem 4: Preferred-path optimality — if any preferred prefix split exists,
    `moeExactPlacement` chooses the *smallest* `nCpuMoe` (maximizing GPU experts). -/
theorem moeExact_optimal_preferred (inp : MoeExactInput) (c0 : Nat)
    (hPref : moeIsPreferred inp c0 = true) :
    ∃ res, moeExactPlacement inp = some res ∧
      moeIsPreferred inp res.nCpuMoe = true ∧
      ∀ c, moeIsPreferred inp c = true → res.nCpuMoe ≤ c := by
  have hc0Le : c0 ≤ inp.expertLayers.length := by
    unfold moeIsPreferred moeIsFeasible at hPref
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hPref
    exact hPref.1.1
  cases hf1 : findFirstNat (moeIsPreferred inp) inp.expertLayers.length with
  | none =>
    have hfalse := findFirstNat_none (moeIsPreferred inp) inp.expertLayers.length hf1 c0 hc0Le
    rw [hfalse] at hPref; cases hPref
  | some c =>
    have ⟨_, hpc, hlt⟩ := findFirstNat_some (moeIsPreferred inp) inp.expertLayers.length c hf1
    refine ⟨mkMoeChoice inp c, by simp [moeExactPlacement, hf1], hpc, ?_⟩
    intro k hpk
    match Nat.lt_or_ge k c with
    | Or.inl hklt =>
      have hfalse := hlt k hklt
      rw [hfalse] at hpk; cases hpk
    | Or.inr hge => exact hge

/-- Theorem 5: Fallback optimality — when no preferred split exists, `moeExactPlacement`
    maximizes spare VRAM across all feasible prefix splits. -/
theorem moeExact_optimal_fallback (inp : MoeExactInput) (res : MoeExactChoice)
    (hNoPref : ∀ c, moeIsPreferred inp c = false)
    (h : moeExactPlacement inp = some res) :
    ∀ c, moeIsFeasible inp c = true → moeSpareAt inp c ≤ res.spare := by
  unfold moeExactPlacement at h
  cases hf1 : findFirstNat (moeIsPreferred inp) inp.expertLayers.length with
  | some c =>
    have ⟨_, hpc, _⟩ := findFirstNat_some (moeIsPreferred inp) inp.expertLayers.length c hf1
    rw [hNoPref c] at hpc; cases hpc
  | none =>
    simp only [hf1] at h
    cases hf2 : findMaxByNat (moeIsFeasible inp) (moeSpareAt inp) inp.expertLayers.length with
    | none => simp [hf2] at h
    | some c =>
      simp only [hf2] at h
      have hres := Option.some.inj h
      subst hres
      have ⟨_, _, hmax⟩ := findMaxByNat_some (moeIsFeasible inp) (moeSpareAt inp)
        inp.expertLayers.length c hf2
      intro k hfk
      have hkLe : k ≤ inp.expertLayers.length := by
        unfold moeIsFeasible at hfk
        simp only [decide_eq_true_eq] at hfk
        exact hfk.1
      exact hmax k hkLe hfk

/-! ## 3. Dense two-pool placement (`_decide_offload`, lines 3308–3363) -/

structure DenseTwoPoolInput where
  nLayers : Nat
  perLayer : Nat
  residualOverhead : Nat
  fullHeadroom : Nat
  usableVram : Nat
  hostUsableRam : Nat
  kvReserve : Nat
  deriving Repr, DecidableEq

structure DenseTwoPoolChoice where
  layersOnGpu : Nat
  ngl : Nat
  modelVram : Nat
  modelRam : Nat
  gpuFixed : Nat
  full : Bool
  deriving Repr, DecidableEq

def denseModelVram (inp : DenseTwoPoolInput) (k : Nat) : Nat :=
  k * inp.perLayer

def denseModelRam (inp : DenseTwoPoolInput) (k : Nat) : Nat :=
  if k = inp.nLayers then 0 else (inp.nLayers - k) * inp.perLayer + inp.residualOverhead

def denseGpuFixed (inp : DenseTwoPoolInput) (k : Nat) : Nat :=
  denseModelVram inp k + (if k = inp.nLayers then inp.fullHeadroom else 0)

/-- Feasibility in both pools (matches `tuner.py` L3332). -/
def denseFitsPools (inp : DenseTwoPoolInput) (k : Nat) : Bool :=
  decide (k ≤ inp.nLayers ∧
          denseModelRam inp k ≤ inp.hostUsableRam ∧
          denseGpuFixed inp k ≤ inp.usableVram)

/-- Exact cross-multiplied check for `min(gpu_capacity, ram_capacity) ≥ kv_reserve`
    without division or `math.inf` (valid for `inp.nLayers > 0`). -/
def denseHoldsKvReserve (inp : DenseTwoPoolInput) (k : Nat) : Bool :=
  denseFitsPools inp k &&
  decide (k * inp.kvReserve ≤ inp.nLayers * (inp.usableVram - denseGpuFixed inp k) ∧
          (inp.nLayers - k) * inp.kvReserve ≤ inp.nLayers * (inp.hostUsableRam - denseModelRam inp k))

def mkDenseChoice (inp : DenseTwoPoolInput) (k : Nat) : DenseTwoPoolChoice :=
  let isFull := decide (k = inp.nLayers)
  { layersOnGpu := k
    ngl := if isFull then 999 else k
    modelVram := denseModelVram inp k
    modelRam := denseModelRam inp k
    gpuFixed := denseGpuFixed inp k
    full := isFull }

/-- Largest `k ∈ [0 .. n]` satisfying `p`. -/
def findLastNat (p : Nat → Bool) : Nat → Option Nat
  | 0 => if p 0 then some 0 else none
  | k + 1 => if p (k + 1) then some (k + 1) else findLastNat p k

/-- Exact model of the `feasible` branch of `tuner.py:_decide_offload` L3308–L3353. -/
def denseTwoPoolFeasible (inp : DenseTwoPoolInput) : Option DenseTwoPoolChoice :=
  if inp.nLayers = 0 then
    none
  else
    match findLastNat (denseHoldsKvReserve inp) inp.nLayers with
    | some k => some (mkDenseChoice inp k)
    | none => none

private theorem findLastNat_some (p : Nat → Bool) :
    ∀ (n c : Nat), findLastNat p n = some c →
      c ≤ n ∧ p c = true ∧ ∀ k, k ≤ n → p k = true → k ≤ c
  | 0, c, h => by
    unfold findLastNat at h
    cases hp : p 0 with
    | false => simp [hp] at h
    | true =>
      simp only [hp, ↓reduceIte] at h
      have hc := Option.some.inj h
      subst hc
      exact ⟨Nat.le_refl 0, hp, fun k hk _ => by omega⟩
  | n + 1, c, h => by
    unfold findLastNat at h
    cases hp : p (n + 1) with
    | true =>
      simp only [hp, ↓reduceIte] at h
      have hc := Option.some.inj h
      subst hc
      exact ⟨Nat.le_refl _, hp, fun k hk _ => hk⟩
    | false =>
      simp only [hp, Bool.false_eq_true, ↓reduceIte] at h
      have ⟨hle, hpc, hmax⟩ := findLastNat_some p n c h
      refine ⟨by omega, hpc, ?_⟩
      intro k hk hpk
      by_cases hkn : k ≤ n
      · exact hmax k hkn hpk
      · have hkeq : k = n + 1 := by omega
        subst hkeq
        rw [hp] at hpk; cases hpk

/-- Theorem 6: Dense two-pool bounds, sentinel consistency (`full → ngl = 999`,
    `¬full → ngl = layersOnGpu`, and `nLayers ≤ 999 → (ngl = 999 ↔ full)`),
    budget soundness, and maximum GPU-layer optimality. -/
theorem denseTwoPool_sound_and_optimal (inp : DenseTwoPoolInput) (res : DenseTwoPoolChoice)
    (h : denseTwoPoolFeasible inp = some res) :
    res.layersOnGpu ≤ inp.nLayers ∧
    (res.full = true → res.ngl = 999) ∧
    (res.full = false → res.ngl = res.layersOnGpu) ∧
    (inp.nLayers ≤ 999 → (res.ngl = 999 ↔ res.full = true)) ∧
    res.modelRam ≤ inp.hostUsableRam ∧
    res.gpuFixed ≤ inp.usableVram ∧
    (∀ k, k ≤ inp.nLayers → denseHoldsKvReserve inp k = true → k ≤ res.layersOnGpu) := by
  unfold denseTwoPoolFeasible at h
  split at h
  · cases h
  · cases hf : findLastNat (denseHoldsKvReserve inp) inp.nLayers with
    | none => simp [hf] at h
    | some k =>
      simp only [hf] at h
      have hres := Option.some.inj h
      subst hres
      have ⟨hle, hkv, hmax⟩ := findLastNat_some (denseHoldsKvReserve inp) inp.nLayers k hf
      have hfits : denseFitsPools inp k = true := by
        unfold denseHoldsKvReserve at hkv
        simp only [Bool.and_eq_true] at hkv
        exact hkv.1
      unfold denseFitsPools at hfits
      simp only [decide_eq_true_eq] at hfits
      refine ⟨hle, ?_, ?_, ?_, hfits.2.1, hfits.2.2, hmax⟩
      · intro hfull
        simp only [mkDenseChoice] at hfull ⊢
        simp [hfull]
      · intro hnfull
        simp only [mkDenseChoice] at hnfull ⊢
        simp [hnfull]
      · intro hle999
        simp only [mkDenseChoice]
        by_cases hkn : k = inp.nLayers
        · simp [hkn]
        · simp only [hkn, decide_false, Bool.false_eq_true, ↓reduceIte, iff_false]
          omega

end AutoTunerFormal.Offload
