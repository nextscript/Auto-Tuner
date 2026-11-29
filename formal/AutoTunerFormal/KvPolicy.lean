import AutoTunerFormal.Basic

/-!
# AutoTunerFormal.KvPolicy

Formal specification and verification of `tuner.py:kv_quant_factor`
(including `q2_1` / `q2_0m` from PR #33243 / RFC #33261), `_turbo_quant_for`,
and `_pick_kv_quant` (including optional experimental Q2 fallback).

All factors are represented in exact `1/800` units (`lcm(100, 32) = 800`), so
every existing percentage (`p / 100 = 8p / 800`) AND the exact ggml `block_q2_1`
ratio (`20 bytes / (64 elems × 2 bytes) = 5/32 = 125/800 = 0.15625`) are exact
natural numbers with zero rounding drift against IEEE-754 binary floats.

Proved properties (16 theorems, zero `sorry`, standard axioms only):
1. `quantFactor800_pos` — every KV quant factor is strictly positive.
2. `quantFactor_q2_exact_block_layout` — `q2_1` matches exact `20 / 128 = 5/32` ggml block ratio.
3. `quantFactor_monotone_ladder` — strict compression ordering along the full quant ladder.
4. `turboQuantFor_nonincreasing` — `turboQuantFor` never increases memory footprint.
5. `pick_clamps_target_ctx` — `targetCtx > modelMaxCtx` behaves identically to `modelMaxCtx`.
6. `pick_prefers_q8_when_fits` — Auto chooses `(q8_0, q8_0)` whenever it fits (even with Q2 enabled).
7. `pick_q4_fallback_iff` — Standard Auto (`allowQ2 = false`) falls back to `(q4_0, q4_0)` iff Q8 fails.
8. `pick_never_upgrades_to_f16` — without an explicit `f16` pin, Auto never emits `f16`.
9. `pick_respects_manual_pins` — manual K/V pins are never overridden when `turbo = false`.
10. `pick_respects_manual_pins_turbo` — manual K/V pins map deterministically under `turbo = true`.
11. `pairFits_q4_of_q8` — if Q8/Q8 fits, Q4/Q4 also fits.
12. `pairFits_q2_of_q4` — if Q4/Q4 fits, both Q4/Q2_1 and Q2_1/Q2_1 also fit.
13. `pick_q2_never_selected_when_disabled` — with `allowQ2 = false`, Q2 is never auto-selected.
14. `pick_q2_never_selected_when_q4_fits` — even with `allowQ2 = true`, Auto never degrades to Q2 if Q4 fits.
15. `pick_q2_prefers_asymmetric_v_before_full_q2` — when Q4 fails, Auto tries `(q4_0, q2_1)` before `(q2_1, q2_1)`.
16. `pick_q2_full_fallback_iff` — Auto falls back to `(q2_1, q2_1)` iff Q8/Q8, Q4/Q4, and Q4/Q2_1 all fail.
-/

namespace AutoTunerFormal.KvPolicy

/-- Supported KV-cache quantization labels (canonicalized; `q2_0m` aliases `q2_1`). -/
inductive KvQuant where
  | f16
  | f8_e4m3
  | q8_0
  | q5_0
  | q4_0
  | q2_1
  | turbo4
  | turbo3
  | turbo3_tcq
  | turbo2
  | turbo2_tcq
  deriving Repr, DecidableEq, BEq

/-- Memory factor relative to F16, scaled by 800 (exact `Nat`, `lcm(100, 32) = 800`).
    `q2_1` is `20 bytes / (64 elems × 2 bytes/elem) = 5/32 = 125/800 = 0.15625`. -/
def quantFactor800 : KvQuant → Nat
  | .f16        => 800   -- 1.00
  | .f8_e4m3    => 400   -- 0.50
  | .q8_0       => 440   -- 0.55
  | .q5_0       => 320   -- 0.40
  | .q4_0       => 256   -- 0.32
  | .q2_1       => 125   -- 0.15625 = 20 / 128 = 5 / 32 (exact block_q2_1)
  | .turbo4     => 216   -- 0.27
  | .turbo3     => 192   -- 0.24
  | .turbo3_tcq => 160   -- 0.20
  | .turbo2     => 128   -- 0.16
  | .turbo2_tcq => 104   -- 0.13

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

/-- Scaled per-token KV cost (`1600 × true_per_token_units`) for a `(k, v)` pair.
    Uses separate `baseK`/`baseV` whenever `baseK + baseV > 0`, otherwise splits
    `baseKv` evenly across K and V. -/
def perTokenCost1600 (baseKv baseK baseV : Nat) (turbo : Bool) (k v : KvQuant) : Nat :=
  let ek := if turbo then turboQuantFor k else k
  let ev := if turbo then turboQuantFor v else v
  let kf := quantFactor800 ek
  let vf := quantFactor800 ev
  if baseK + baseV > 0 then
    2 * (baseK * kf + baseV * vf)
  else
    baseKv * (kf + vf)

/-- Exact divisibility-free budget check corresponding to
    `per_tok <= 0 or int(budget_mb * 0.98 / per_tok) >= target_ctx`
    (`0.98 × 1600 = 1568` exact). -/
def pairFits (effCtx budgetUnits baseKv baseK baseV : Nat) (turbo : Bool)
    (k v : KvQuant) : Bool :=
  let cost := perTokenCost1600 baseKv baseK baseV turbo k v
  decide (cost = 0 ∨ effCtx * cost ≤ budgetUnits * 1568)

/-- Exact specification of `tuner.py:_pick_kv_quant`.
    Standard Auto (`allowQ2 = false` or `turbo = true`) tries Q8 → Q4.
    Experimental Q2 fallback (`allowQ2 = true` and `turbo = false`) tries
    `(q8_0, q8_0) → (q4_0, q4_0) → (q4_0, q2_1) → (q2_1, q2_1)`, preserving
    any manual K/V pin on every step. -/
def pickKvQuant (targetCtx modelMaxCtx budgetUnits baseKv baseK baseV : Nat)
    (turbo : Bool) (forceK forceV : Option KvQuant) (allowQ2 : Bool := false) :
    KvQuant × KvQuant :=
  let effCtx := effectiveTargetCtx targetCtx modelMaxCtx
  let k1 := forceK.getD .q8_0
  let v1 := forceV.getD .q8_0
  let k2 := forceK.getD .q4_0
  let v2 := forceV.getD .q4_0
  let chosen :=
    if pairFits effCtx budgetUnits baseKv baseK baseV turbo k1 v1 then
      (k1, v1)
    else if !allowQ2 || turbo then
      (k2, v2)
    else if pairFits effCtx budgetUnits baseKv baseK baseV false k2 v2 then
      (k2, v2)
    else
      let k3 := forceK.getD .q4_0
      let v3 := forceV.getD .q2_1
      if pairFits effCtx budgetUnits baseKv baseK baseV false k3 v3 then
        (k3, v3)
      else
        (forceK.getD .q2_1, forceV.getD .q2_1)
  if turbo then
    (turboQuantFor chosen.1, turboQuantFor chosen.2)
  else
    chosen

/-! ## Main Public Theorems -/

/-- Theorem 1: Every KV quant factor is strictly positive (no division by zero). -/
theorem quantFactor800_pos (q : KvQuant) : quantFactor800 q > 0 := by
  cases q <;> decide

/-- Theorem 2: `q2_1` matches the exact ggml `block_q2_1` layout
    (`20 bytes / (64 elems × 2 bytes per F16 elem) = 20 / 128 = 5 / 32`). -/
theorem quantFactor_q2_exact_block_layout :
    quantFactor800 .q2_1 * (64 * 2) = 20 * quantFactor800 .f16 := by
  decide

/-- Theorem 3: Strict compression monotonicity along the main quantization ladder. -/
theorem quantFactor_monotone_ladder :
    quantFactor800 .f16 > quantFactor800 .q8_0 ∧
    quantFactor800 .q8_0 > quantFactor800 .q5_0 ∧
    quantFactor800 .q5_0 > quantFactor800 .q4_0 ∧
    quantFactor800 .q4_0 > quantFactor800 .turbo4 ∧
    quantFactor800 .turbo4 > quantFactor800 .turbo3 ∧
    quantFactor800 .turbo3 > quantFactor800 .turbo2 ∧
    quantFactor800 .turbo2 > quantFactor800 .q2_1 ∧
    quantFactor800 .q2_1 > quantFactor800 .turbo2_tcq := by
  decide

/-- Theorem 4: `turboQuantFor` never increases memory footprint. -/
theorem turboQuantFor_nonincreasing (q : KvQuant) :
    quantFactor800 (turboQuantFor q) ≤ quantFactor800 q := by
  cases q <;> decide

/-- Theorem 5: Clamping invariance — any `targetCtx > modelMaxCtx` (with `modelMaxCtx > 0`)
    yields the exact same KV pair as `modelMaxCtx`. -/
theorem pick_clamps_target_ctx (targetCtx modelMaxCtx budgetUnits baseKv baseK baseV : Nat)
    (turbo : Bool) (forceK forceV : Option KvQuant) (allowQ2 : Bool)
    (hMax : modelMaxCtx > 0) (hGt : targetCtx > modelMaxCtx) :
    pickKvQuant targetCtx modelMaxCtx budgetUnits baseKv baseK baseV turbo forceK forceV allowQ2 =
    pickKvQuant modelMaxCtx modelMaxCtx budgetUnits baseKv baseK baseV turbo forceK forceV allowQ2 := by
  unfold pickKvQuant effectiveTargetCtx
  have h1 : modelMaxCtx > 0 ∧ targetCtx > modelMaxCtx := ⟨hMax, hGt⟩
  simp [h1]

/-- Theorem 6: Auto prefers `(q8_0, q8_0)` whenever it fits, even with `allowQ2 = true`. -/
theorem pick_prefers_q8_when_fits (targetCtx modelMaxCtx budgetUnits baseKv baseK baseV : Nat)
    (allowQ2 : Bool)
    (hFits : pairFits (effectiveTargetCtx targetCtx modelMaxCtx)
              budgetUnits baseKv baseK baseV false .q8_0 .q8_0 = true) :
    pickKvQuant targetCtx modelMaxCtx budgetUnits baseKv baseK baseV false none none allowQ2 =
    (.q8_0, .q8_0) := by
  unfold pickKvQuant
  simp [hFits]

/-- Theorem 7: Standard Auto (`allowQ2 = false`) falls back to `(q4_0, q4_0)` iff Q8 fails. -/
theorem pick_q4_fallback_iff (targetCtx modelMaxCtx budgetUnits baseKv baseK baseV : Nat) :
    pickKvQuant targetCtx modelMaxCtx budgetUnits baseKv baseK baseV false none none false =
      (.q4_0, .q4_0) ↔
    pairFits (effectiveTargetCtx targetCtx modelMaxCtx)
      budgetUnits baseKv baseK baseV false .q8_0 .q8_0 = false := by
  unfold pickKvQuant
  cases h : pairFits (effectiveTargetCtx targetCtx modelMaxCtx)
      budgetUnits baseKv baseK baseV false .q8_0 .q8_0 <;> simp [h]

/-- Theorem 8: Auto never upgrades to `f16` unless the user explicitly pinned `f16`. -/
theorem pick_never_upgrades_to_f16 (targetCtx modelMaxCtx budgetUnits baseKv baseK baseV : Nat)
    (turbo : Bool) (forceK forceV : Option KvQuant) (allowQ2 : Bool)
    (hK : forceK ≠ some .f16) (hV : forceV ≠ some .f16) :
    let res := pickKvQuant targetCtx modelMaxCtx budgetUnits baseKv baseK baseV turbo forceK forceV allowQ2
    res.1 ≠ .f16 ∧ res.2 ≠ .f16 := by
  unfold pickKvQuant
  have hTurboNe : ∀ q, turboQuantFor q ≠ .f16 := by
    intro q; cases q <;> decide
  cases turbo with
  | true =>
    simp only [↓reduceIte]
    exact ⟨hTurboNe _, hTurboNe _⟩
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte, Bool.or_false]
    have hkNotF16 : ∀ q, q ≠ .f16 → forceK.getD q ≠ .f16 := by
      intro q hq
      cases forceK with
      | none => exact hq
      | some k =>
        simp only [Option.getD_some]
        intro he; exact hK (congrArg some he)
    have hvNotF16 : ∀ q, q ≠ .f16 → forceV.getD q ≠ .f16 := by
      intro q hq
      cases forceV with
      | none => exact hq
      | some v =>
        simp only [Option.getD_some]
        intro he; exact hV (congrArg some he)
    split
    · exact ⟨hkNotF16 .q8_0 (by decide), hvNotF16 .q8_0 (by decide)⟩
    · split
      · exact ⟨hkNotF16 .q4_0 (by decide), hvNotF16 .q4_0 (by decide)⟩
      · split
        · exact ⟨hkNotF16 .q4_0 (by decide), hvNotF16 .q4_0 (by decide)⟩
        · split
          · exact ⟨hkNotF16 .q4_0 (by decide), hvNotF16 .q2_1 (by decide)⟩
          · exact ⟨hkNotF16 .q2_1 (by decide), hvNotF16 .q2_1 (by decide)⟩

/-- Theorem 9: Manual K/V pins are strictly preserved when `turbo = false`. -/
theorem pick_respects_manual_pins (targetCtx modelMaxCtx budgetUnits baseKv baseK baseV : Nat)
    (forceK forceV : Option KvQuant) (allowQ2 : Bool) :
    (∀ k, forceK = some k →
      (pickKvQuant targetCtx modelMaxCtx budgetUnits baseKv baseK baseV false forceK forceV allowQ2).1 = k) ∧
    (∀ v, forceV = some v →
      (pickKvQuant targetCtx modelMaxCtx budgetUnits baseKv baseK baseV false forceK forceV allowQ2).2 = v) := by
  constructor
  · intro k hk
    subst hk
    simp only [pickKvQuant, Bool.false_eq_true, ↓reduceIte, Bool.or_false, Option.getD_some]
    split
    · rfl
    · split
      · rfl
      · split
        · rfl
        · split <;> rfl
  · intro v hv
    subst hv
    simp only [pickKvQuant, Bool.false_eq_true, ↓reduceIte, Bool.or_false, Option.getD_some]
    split
    · rfl
    · split
      · rfl
      · split <;> rfl

/-- Theorem 10: Under `turbo = true`, manual K/V pins map deterministically via `turboQuantFor`. -/
theorem pick_respects_manual_pins_turbo (targetCtx modelMaxCtx budgetUnits baseKv baseK baseV : Nat)
    (forceK forceV : Option KvQuant) (allowQ2 : Bool) :
    (∀ k, forceK = some k →
      (pickKvQuant targetCtx modelMaxCtx budgetUnits baseKv baseK baseV true forceK forceV allowQ2).1 =
        turboQuantFor k) ∧
    (∀ v, forceV = some v →
      (pickKvQuant targetCtx modelMaxCtx budgetUnits baseKv baseK baseV true forceK forceV allowQ2).2 =
        turboQuantFor v) := by
  constructor
  · intro k hk
    subst hk
    simp only [pickKvQuant, ↓reduceIte, Bool.or_true, Option.getD_some]
    split <;> rfl
  · intro v hv
    subst hv
    simp only [pickKvQuant, ↓reduceIte, Bool.or_true, Option.getD_some]
    split <;> rfl

private theorem pairFits_mono_factors (effCtx budgetUnits baseKv baseK baseV : Nat)
    (turbo : Bool) (k1 v1 k2 v2 : KvQuant)
    (hK : quantFactor800 (if turbo then turboQuantFor k2 else k2) ≤
          quantFactor800 (if turbo then turboQuantFor k1 else k1))
    (hV : quantFactor800 (if turbo then turboQuantFor v2 else v2) ≤
          quantFactor800 (if turbo then turboQuantFor v1 else v1))
    (hFits : pairFits effCtx budgetUnits baseKv baseK baseV turbo k1 v1 = true) :
    pairFits effCtx budgetUnits baseKv baseK baseV turbo k2 v2 = true := by
  unfold pairFits perTokenCost1600 at hFits ⊢
  simp only [decide_eq_true_eq] at hFits ⊢
  have hCostLe :
      (if baseK + baseV > 0 then
        2 * (baseK * quantFactor800 (if turbo then turboQuantFor k2 else k2) +
             baseV * quantFactor800 (if turbo then turboQuantFor v2 else v2))
      else
        baseKv * (quantFactor800 (if turbo then turboQuantFor k2 else k2) +
                  quantFactor800 (if turbo then turboQuantFor v2 else v2))) ≤
      (if baseK + baseV > 0 then
        2 * (baseK * quantFactor800 (if turbo then turboQuantFor k1 else k1) +
             baseV * quantFactor800 (if turbo then turboQuantFor v1 else v1))
      else
        baseKv * (quantFactor800 (if turbo then turboQuantFor k1 else k1) +
                  quantFactor800 (if turbo then turboQuantFor v1 else v1))) := by
    by_cases hkv : baseK + baseV > 0
    · simp only [hkv, ↓reduceIte]
      exact Nat.mul_le_mul_left 2
        (Nat.add_le_add (Nat.mul_le_mul_left baseK hK) (Nat.mul_le_mul_left baseV hV))
    · simp only [hkv, ↓reduceIte]
      exact Nat.mul_le_mul_left baseKv (Nat.add_le_add hK hV)
  rcases hFits with h0 | hle
  · left
    rw [h0] at hCostLe
    exact Nat.eq_zero_of_le_zero hCostLe
  · right
    exact Nat.le_trans (Nat.mul_le_mul_left effCtx hCostLe) hle

/-- Theorem 11: Q8 never requires strictly less memory than Q4, so if Q8 fits, Q4 also fits. -/
theorem pairFits_q4_of_q8 (effCtx budgetUnits baseKv baseK baseV : Nat) (turbo : Bool)
    (hQ8 : pairFits effCtx budgetUnits baseKv baseK baseV turbo .q8_0 .q8_0 = true) :
    pairFits effCtx budgetUnits baseKv baseK baseV turbo .q4_0 .q4_0 = true := by
  cases turbo
  · exact pairFits_mono_factors effCtx budgetUnits baseKv baseK baseV false .q8_0 .q8_0 .q4_0 .q4_0
      (by decide) (by decide) hQ8
  · exact pairFits_mono_factors effCtx budgetUnits baseKv baseK baseV true .q8_0 .q8_0 .q4_0 .q4_0
      (by decide) (by decide) hQ8

/-- Theorem 12: If Q4/Q4 fits, both `(q4_0, q2_1)` and `(q2_1, q2_1)` also fit. -/
theorem pairFits_q2_of_q4 (effCtx budgetUnits baseKv baseK baseV : Nat)
    (hQ4 : pairFits effCtx budgetUnits baseKv baseK baseV false .q4_0 .q4_0 = true) :
    pairFits effCtx budgetUnits baseKv baseK baseV false .q4_0 .q2_1 = true ∧
    pairFits effCtx budgetUnits baseKv baseK baseV false .q2_1 .q2_1 = true := by
  exact ⟨pairFits_mono_factors effCtx budgetUnits baseKv baseK baseV false .q4_0 .q4_0 .q4_0 .q2_1
           (by decide) (by decide) hQ4,
         pairFits_mono_factors effCtx budgetUnits baseKv baseK baseV false .q4_0 .q4_0 .q2_1 .q2_1
           (by decide) (by decide) hQ4⟩

/-- Theorem 13: Without `allowQ2 = true`, Auto NEVER selects `q2_1` unless manually pinned. -/
theorem pick_q2_never_selected_when_disabled
    (targetCtx modelMaxCtx budgetUnits baseKv baseK baseV : Nat)
    (turbo : Bool) (forceK forceV : Option KvQuant)
    (hK : forceK ≠ some .q2_1) (hV : forceV ≠ some .q2_1) :
    let res := pickKvQuant targetCtx modelMaxCtx budgetUnits baseKv baseK baseV turbo forceK forceV false
    res.1 ≠ .q2_1 ∧ res.2 ≠ .q2_1 := by
  unfold pickKvQuant
  have hTurboQ2 : ∀ q, q ≠ .q2_1 → turboQuantFor q ≠ .q2_1 := by
    intro q hq; cases q <;> simp_all [turboQuantFor]
  have hkNotQ2 : ∀ q, q ≠ .q2_1 → forceK.getD q ≠ .q2_1 := by
    intro q hq
    cases forceK with
    | none => exact hq
    | some k => simp only [Option.getD_some]; intro he; exact hK (congrArg some he)
  have hvNotQ2 : ∀ q, q ≠ .q2_1 → forceV.getD q ≠ .q2_1 := by
    intro q hq
    cases forceV with
    | none => exact hq
    | some v => simp only [Option.getD_some]; intro he; exact hV (congrArg some he)
  simp only [Bool.not_false, Bool.true_or, ↓reduceIte]
  cases turbo with
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    split
    · exact ⟨hkNotQ2 .q8_0 (by decide), hvNotQ2 .q8_0 (by decide)⟩
    · exact ⟨hkNotQ2 .q4_0 (by decide), hvNotQ2 .q4_0 (by decide)⟩
  | true =>
    simp only [↓reduceIte]
    split
    · exact ⟨hTurboQ2 _ (hkNotQ2 .q8_0 (by decide)), hTurboQ2 _ (hvNotQ2 .q8_0 (by decide))⟩
    · exact ⟨hTurboQ2 _ (hkNotQ2 .q4_0 (by decide)), hTurboQ2 _ (hvNotQ2 .q4_0 (by decide))⟩

/-- Theorem 14: Even with `allowQ2 = true`, Auto NEVER degrades to `q2_1` when `(q4_0, q4_0)` fits. -/
theorem pick_q2_never_selected_when_q4_fits
    (targetCtx modelMaxCtx budgetUnits baseKv baseK baseV : Nat)
    (hQ4 : pairFits (effectiveTargetCtx targetCtx modelMaxCtx)
             budgetUnits baseKv baseK baseV false .q4_0 .q4_0 = true) :
    let res := pickKvQuant targetCtx modelMaxCtx budgetUnits baseKv baseK baseV false none none true
    res.1 ≠ .q2_1 ∧ res.2 ≠ .q2_1 := by
  unfold pickKvQuant
  simp only [Bool.not_true, Bool.false_or, Bool.false_eq_true, ↓reduceIte, Option.getD_none, hQ4]
  split <;> decide

/-- Theorem 15: When Q8 and Q4 fail under `allowQ2 = true`, Auto picks asymmetric
    `(q4_0, q2_1)` before dropping both sides to `(q2_1, q2_1)`. -/
theorem pick_q2_prefers_asymmetric_v_before_full_q2
    (targetCtx modelMaxCtx budgetUnits baseKv baseK baseV : Nat)
    (hNoQ8 : pairFits (effectiveTargetCtx targetCtx modelMaxCtx)
               budgetUnits baseKv baseK baseV false .q8_0 .q8_0 = false)
    (hNoQ4 : pairFits (effectiveTargetCtx targetCtx modelMaxCtx)
               budgetUnits baseKv baseK baseV false .q4_0 .q4_0 = false)
    (hAsym : pairFits (effectiveTargetCtx targetCtx modelMaxCtx)
               budgetUnits baseKv baseK baseV false .q4_0 .q2_1 = true) :
    pickKvQuant targetCtx modelMaxCtx budgetUnits baseKv baseK baseV false none none true =
    (.q4_0, .q2_1) := by
  unfold pickKvQuant
  simp [hNoQ8, hNoQ4, hAsym]

/-- Theorem 16: Full `(q2_1, q2_1)` fallback occurs if and only if Q8/Q8, Q4/Q4, and
    asymmetric Q4/Q2_1 all fail to fit. -/
theorem pick_q2_full_fallback_iff
    (targetCtx modelMaxCtx budgetUnits baseKv baseK baseV : Nat) :
    pickKvQuant targetCtx modelMaxCtx budgetUnits baseKv baseK baseV false none none true =
      (.q2_1, .q2_1) ↔
    (pairFits (effectiveTargetCtx targetCtx modelMaxCtx)
        budgetUnits baseKv baseK baseV false .q8_0 .q8_0 = false ∧
     pairFits (effectiveTargetCtx targetCtx modelMaxCtx)
        budgetUnits baseKv baseK baseV false .q4_0 .q4_0 = false ∧
     pairFits (effectiveTargetCtx targetCtx modelMaxCtx)
        budgetUnits baseKv baseK baseV false .q4_0 .q2_1 = false) := by
  unfold pickKvQuant
  cases h8 : pairFits (effectiveTargetCtx targetCtx modelMaxCtx)
      budgetUnits baseKv baseK baseV false .q8_0 .q8_0
  · cases h4 : pairFits (effectiveTargetCtx targetCtx modelMaxCtx)
        budgetUnits baseKv baseK baseV false .q4_0 .q4_0
    · cases ha : pairFits (effectiveTargetCtx targetCtx modelMaxCtx)
          budgetUnits baseKv baseK baseV false .q4_0 .q2_1 <;> simp [h8, h4, ha]
    · simp [h8, h4]
  · simp [h8]

end AutoTunerFormal.KvPolicy
