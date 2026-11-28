import AutoTunerFormal.Basic

/-!
# AutoTunerFormal.KvPolicy

Formal specification and verification of `tuner.py:kv_quant_factor`
(lines 2880–2915), `_turbo_quant_for` (lines 3779–3796), and
`_pick_kv_quant` (lines 3829–3908).

Note on the `turbo + manual pin` interaction (verified against `tuner.py`
lines 3904–3906 and 5183–5212):
`tuner.py` intentionally maps manual pins through `_turbo_quant_for` whenever
`turbo=True` (`kv_quant_strategy = "manual+turbo"`), both when both sides are
pinned and when only one side is pinned. This specification codifies and proves
that exact contract (`pick_respects_manual_pins` and `pick_respects_manual_pins_turbo`).

Proved properties:
1. `quantFactorPct_pos` — every KV quant factor is strictly positive.
2. `quantFactor_monotone_ladder` — strict compression ordering along the quant ladder.
3. `pick_clamps_target_ctx` — `targetCtx > modelMaxCtx` behaves identically to `modelMaxCtx`.
4. `pick_prefers_q8_when_fits` — Auto chooses `(q8_0, q8_0)` whenever it fits.
5. `pick_q4_fallback_iff` — Auto falls back to `(q4_0, q4_0)` iff `(q8_0, q8_0)` does not fit.
6. `pick_never_upgrades_to_f16` — without an explicit `f16` pin, Auto never emits `f16`.
7. `pick_respects_manual_pins` & `pick_respects_manual_pins_turbo` — manual K/V pins
   are never overridden (and map deterministically under `turbo=true`).
-/

namespace AutoTunerFormal.KvPolicy

/-- Supported KV-cache quantization labels (canonicalized). -/
inductive KvQuant where
  | f16
  | f8_e4m3
  | q8_0
  | q5_0
  | q4_0
  | turbo4
  | turbo3
  | turbo3_tcq
  | turbo2
  | turbo2_tcq
  deriving Repr, DecidableEq, BEq

/-- Memory factor relative to F16, scaled by 100 (exact `Nat` percentage). -/
def quantFactorPct : KvQuant → Nat
  | .f16        => 100
  | .f8_e4m3    => 50
  | .q8_0       => 55
  | .q5_0       => 40
  | .q4_0       => 32
  | .turbo4     => 27
  | .turbo3     => 24
  | .turbo3_tcq => 20
  | .turbo2     => 16
  | .turbo2_tcq => 13

/-- Mapping from standard KV quant labels to TurboQuant equivalents
    (mirrors `tuner.py:_TURBO_QUANT_MAP`). -/
def turboQuantFor : KvQuant → KvQuant
  | .f16  => .turbo4
  | .q8_0 => .turbo4
  | .q5_0 => .turbo3
  | .q4_0 => .turbo3
  | other => other

/-- Effective target context clamped by `modelMaxCtx` when positive. -/
def effectiveTargetCtx (targetCtx modelMaxCtx : Nat) : Nat :=
  if modelMaxCtx > 0 ∧ targetCtx > modelMaxCtx then modelMaxCtx else targetCtx

/-- Scaled per-token KV cost (`200 × true_per_token_units`) for a `(k, v)` pair.
    Uses separate `baseK`/`baseV` whenever `baseK + baseV > 0`, otherwise splits
    `baseKv` evenly across K and V. -/
def perTokenCost200 (baseKv baseK baseV : Nat) (turbo : Bool) (k v : KvQuant) : Nat :=
  let ek := if turbo then turboQuantFor k else k
  let ev := if turbo then turboQuantFor v else v
  let kf := quantFactorPct ek
  let vf := quantFactorPct ev
  if baseK + baseV > 0 then
    2 * (baseK * kf + baseV * vf)
  else
    baseKv * (kf + vf)

/-- Exact divisibility-free budget check corresponding to
    `per_tok <= 0 or int(budget_mb * 0.98 / per_tok) >= target_ctx`. -/
def pairFits (effCtx budgetUnits baseKv baseK baseV : Nat) (turbo : Bool)
    (k v : KvQuant) : Bool :=
  let cost := perTokenCost200 baseKv baseK baseV turbo k v
  decide (cost = 0 ∨ effCtx * cost ≤ budgetUnits * 196)

/-- Exact specification of `tuner.py:_pick_kv_quant`.
    Tries `(forceK.getD q8_0, forceV.getD q8_0)` first, falling back to
    `(forceK.getD q4_0, forceV.getD q4_0)` if Q8 cannot hold `effectiveTargetCtx`. -/
def pickKvQuant (targetCtx modelMaxCtx budgetUnits baseKv baseK baseV : Nat)
    (turbo : Bool) (forceK forceV : Option KvQuant) : KvQuant × KvQuant :=
  let effCtx := effectiveTargetCtx targetCtx modelMaxCtx
  let k1 := forceK.getD .q8_0
  let v1 := forceV.getD .q8_0
  let k2 := forceK.getD .q4_0
  let v2 := forceV.getD .q4_0
  let chosen :=
    if pairFits effCtx budgetUnits baseKv baseK baseV turbo k1 v1 then
      (k1, v1)
    else
      (k2, v2)
  if turbo then
    (turboQuantFor chosen.1, turboQuantFor chosen.2)
  else
    chosen

/-! ## Main Public Theorems -/

/-- Theorem 1: Every KV quant factor is strictly positive (no division by zero). -/
theorem quantFactorPct_pos (q : KvQuant) : quantFactorPct q > 0 := by
  cases q <;> decide

/-- Theorem 2: Strict compression monotonicity along the main quantization ladder. -/
theorem quantFactor_monotone_ladder :
    quantFactorPct .f16 > quantFactorPct .q8_0 ∧
    quantFactorPct .q8_0 > quantFactorPct .q5_0 ∧
    quantFactorPct .q5_0 > quantFactorPct .q4_0 ∧
    quantFactorPct .q4_0 > quantFactorPct .turbo4 ∧
    quantFactorPct .turbo4 > quantFactorPct .turbo3 ∧
    quantFactorPct .turbo3 > quantFactorPct .turbo2 := by
  decide

/-- Bonus monotonicity: `turboQuantFor` never increases memory footprint. -/
theorem turboQuantFor_nonincreasing (q : KvQuant) :
    quantFactorPct (turboQuantFor q) ≤ quantFactorPct q := by
  cases q <;> decide

/-- Theorem 3: Clamping invariance — any `targetCtx > modelMaxCtx` (with `modelMaxCtx > 0`)
    yields the exact same KV pair as `modelMaxCtx`. -/
theorem pick_clamps_target_ctx (targetCtx modelMaxCtx budgetUnits baseKv baseK baseV : Nat)
    (turbo : Bool) (forceK forceV : Option KvQuant)
    (hMax : modelMaxCtx > 0) (hGt : targetCtx > modelMaxCtx) :
    pickKvQuant targetCtx modelMaxCtx budgetUnits baseKv baseK baseV turbo forceK forceV =
    pickKvQuant modelMaxCtx modelMaxCtx budgetUnits baseKv baseK baseV turbo forceK forceV := by
  unfold pickKvQuant effectiveTargetCtx
  have h1 : modelMaxCtx > 0 ∧ targetCtx > modelMaxCtx := ⟨hMax, hGt⟩
  simp [h1]

/-- Theorem 4: Auto prefers `(q8_0, q8_0)` whenever it fits the budget. -/
theorem pick_prefers_q8_when_fits (targetCtx modelMaxCtx budgetUnits baseKv baseK baseV : Nat)
    (hFits : pairFits (effectiveTargetCtx targetCtx modelMaxCtx)
              budgetUnits baseKv baseK baseV false .q8_0 .q8_0 = true) :
    pickKvQuant targetCtx modelMaxCtx budgetUnits baseKv baseK baseV false none none =
    (.q8_0, .q8_0) := by
  unfold pickKvQuant
  simp [hFits]

/-- Theorem 5: Auto falls back to `(q4_0, q4_0)` if and only if `(q8_0, q8_0)` does not fit. -/
theorem pick_q4_fallback_iff (targetCtx modelMaxCtx budgetUnits baseKv baseK baseV : Nat) :
    pickKvQuant targetCtx modelMaxCtx budgetUnits baseKv baseK baseV false none none =
      (.q4_0, .q4_0) ↔
    pairFits (effectiveTargetCtx targetCtx modelMaxCtx)
      budgetUnits baseKv baseK baseV false .q8_0 .q8_0 = false := by
  unfold pickKvQuant
  cases h : pairFits (effectiveTargetCtx targetCtx modelMaxCtx)
      budgetUnits baseKv baseK baseV false .q8_0 .q8_0 <;> simp [h]

/-- Theorem 6: Auto never upgrades to `f16` unless the user explicitly pinned `f16`. -/
theorem pick_never_upgrades_to_f16 (targetCtx modelMaxCtx budgetUnits baseKv baseK baseV : Nat)
    (turbo : Bool) (forceK forceV : Option KvQuant)
    (hK : forceK ≠ some .f16) (hV : forceV ≠ some .f16) :
    let res := pickKvQuant targetCtx modelMaxCtx budgetUnits baseKv baseK baseV turbo forceK forceV
    res.1 ≠ .f16 ∧ res.2 ≠ .f16 := by
  unfold pickKvQuant
  have hTurboNe : ∀ q, turboQuantFor q ≠ .f16 := by
    intro q; cases q <;> decide
  cases turbo with
  | true =>
    simp only [↓reduceIte]
    exact ⟨hTurboNe _, hTurboNe _⟩
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    cases forceK with
    | none =>
      cases forceV with
      | none =>
        split <;> simp
      | some v =>
        have hv : v ≠ .f16 := by intro he; exact hV (congrArg some he)
        split <;> simp [hv]
    | some k =>
      have hk : k ≠ .f16 := by intro he; exact hK (congrArg some he)
      cases forceV with
      | none =>
        split <;> simp [hk]
      | some v =>
        have hv : v ≠ .f16 := by intro he; exact hV (congrArg some he)
        split <;> simp [hk, hv]

/-- Theorem 7a: Manual K/V pins are strictly preserved when `turbo = false`. -/
theorem pick_respects_manual_pins (targetCtx modelMaxCtx budgetUnits baseKv baseK baseV : Nat)
    (forceK forceV : Option KvQuant) :
    (∀ k, forceK = some k →
      (pickKvQuant targetCtx modelMaxCtx budgetUnits baseKv baseK baseV false forceK forceV).1 = k) ∧
    (∀ v, forceV = some v →
      (pickKvQuant targetCtx modelMaxCtx budgetUnits baseKv baseK baseV false forceK forceV).2 = v) := by
  constructor
  · intro k hk
    subst hk
    simp only [pickKvQuant, Bool.false_eq_true, ↓reduceIte, Option.getD_some]
    split <;> rfl
  · intro v hv
    subst hv
    simp only [pickKvQuant, Bool.false_eq_true, ↓reduceIte, Option.getD_some]
    split <;> rfl

/-- Theorem 7b: Under `turbo = true`, manual K/V pins map deterministically via
    `turboQuantFor` (matching `tuner.py`'s `manual+turbo` strategy). -/
theorem pick_respects_manual_pins_turbo (targetCtx modelMaxCtx budgetUnits baseKv baseK baseV : Nat)
    (forceK forceV : Option KvQuant) :
    (∀ k, forceK = some k →
      (pickKvQuant targetCtx modelMaxCtx budgetUnits baseKv baseK baseV true forceK forceV).1 =
        turboQuantFor k) ∧
    (∀ v, forceV = some v →
      (pickKvQuant targetCtx modelMaxCtx budgetUnits baseKv baseK baseV true forceK forceV).2 =
        turboQuantFor v) := by
  constructor
  · intro k hk
    subst hk
    simp only [pickKvQuant, ↓reduceIte, Option.getD_some]
    split <;> rfl
  · intro v hv
    subst hv
    simp only [pickKvQuant, ↓reduceIte, Option.getD_some]
    split <;> rfl

/-- Bonus: Q8 never requires strictly less memory than Q4, so if Q8 fits, Q4 also fits. -/
theorem pairFits_q4_of_q8 (effCtx budgetUnits baseKv baseK baseV : Nat) (turbo : Bool)
    (hQ8 : pairFits effCtx budgetUnits baseKv baseK baseV turbo .q8_0 .q8_0 = true) :
    pairFits effCtx budgetUnits baseKv baseK baseV turbo .q4_0 .q4_0 = true := by
  unfold pairFits perTokenCost200 at hQ8 ⊢
  simp only [decide_eq_true_eq] at hQ8 ⊢
  cases turbo <;> split at hQ8 <;> simp_all [turboQuantFor, quantFactorPct] <;>
    rcases hQ8 with h0 | hle
  · left; omega
  · right; exact Nat.le_trans (Nat.mul_le_mul_left effCtx (by omega)) hle
  · left; omega
  · right; exact Nat.le_trans (Nat.mul_le_mul_left effCtx (Nat.mul_le_mul_left baseKv (by decide))) hle
  · left; omega
  · right; exact Nat.le_trans (Nat.mul_le_mul_left effCtx (by omega)) hle
  · left; omega
  · right; exact Nat.le_trans (Nat.mul_le_mul_left effCtx (Nat.mul_le_mul_left baseKv (by decide))) hle

end AutoTunerFormal.KvPolicy
