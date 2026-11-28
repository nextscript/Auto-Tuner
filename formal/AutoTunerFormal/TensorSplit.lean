import AutoTunerFormal.Basic

/-!
# AutoTunerFormal.TensorSplit

Formal specification and verification of `tuner.py:_split_layers_by_bytes`
(lines 3660–3760) using exact `Nat` byte arithmetic (no IEEE-754 floats or
`1e-9` tolerances).

Proved properties:
1. `split_length` — output length equals number of devices.
2. `split_sum_layers` — output counts sum to total number of layers.
3. `split_degenerate_nonzero` — for `n_dev > 0` and `n_lay > 0`, never all zeros.
4. `frontFill_front_caps` — every non-last device respects its capacity after front-fill.
5. `fixup_preserves_invariants` — fix-up preserves length, layer sum, and non-last caps.
6. `fixup_terminates_and_stable` — fix-up reaches a true fixpoint within `n_lay * n_dev` steps.
7. `fixup_local_optimality` — at fixpoint, no overloaded device `j+1` can shift its
   boundary layer onto device `j` without exceeding `caps[j]`.
-/

namespace AutoTunerFormal.TensorSplit

/-- Starting layer index assigned to device `j`. -/
def devStart (counts : List Nat) (j : Nat) : Nat :=
  listSum (counts.take j)

/-- Total bytes assigned to device `j`. -/
def devBytes (layerBytes counts : List Nat) (j : Nat) : Nat :=
  listSum ((layerBytes.drop (devStart counts j)).take (counts.getD j 0))

/-- Weighted potential `∑ i * counts[i]`, strictly decreasing on every left-shift. -/
def weightedPotentialAux (idx : Nat) : List Nat → Nat
  | [] => 0
  | c :: cs => idx * c + weightedPotentialAux (idx + 1) cs

def weightedPotential (counts : List Nat) : Nat :=
  weightedPotentialAux 0 counts

/-- Degenerate even split when `totalBytes = 0` or `totalCap = 0`. -/
def evenSplit (nLay nDev : Nat) : List Nat :=
  if nDev = 0 then
    []
  else
    List.replicate (nDev - 1) (nLay / nDev) ++
      [nLay / nDev + (nLay - (nLay / nDev) * nDev)]

/-- Greedy front-fill for one non-last device using exact cross-multiplication
    instead of floating-point targets. -/
def takeForDevice (totalBytes totalCap cap : Nat) : Nat → List Nat → Nat × List Nat
  | _, [] => (0, [])
  | acc, w :: rest =>
    if acc + w > cap then
      (0, w :: rest)
    else if (acc + w) * totalCap > totalBytes * cap ∧
            (2 * acc + w) * totalCap ≥ 2 * totalBytes * cap then
      (0, w :: rest)
    else
      ((takeForDevice totalBytes totalCap cap (acc + w) rest).1 + 1,
       (takeForDevice totalBytes totalCap cap (acc + w) rest).2)

/-- Front-fill across all devices; the last device receives all remaining layers. -/
def frontFillAux (totalBytes totalCap : Nat) : List Nat → List Nat → List Nat
  | [], _ => []
  | [_], rem => [rem.length]
  | cap :: c :: cs, rem =>
    (takeForDevice totalBytes totalCap cap 0 rem).1 ::
      frontFillAux totalBytes totalCap (c :: cs) (takeForDevice totalBytes totalCap cap 0 rem).2

def frontFill (layerBytes caps : List Nat) : List Nat :=
  frontFillAux (listSum layerBytes) (listSum caps) caps layerBytes

/-- Whether device `j+1` is overloaded and its first layer fits on device `j`. -/
def canShiftAt (layerBytes caps counts : List Nat) (j : Nat) : Bool :=
  if h : j + 1 < counts.length ∧ j + 1 < caps.length then
    match layerBytes[devStart counts (j + 1)]? with
    | none => false
    | some w =>
      decide (counts[j + 1] > 0 ∧
              devBytes layerBytes counts (j + 1) > caps[j + 1] ∧
              devBytes layerBytes counts j + w ≤ caps[j]'(by omega))
  else
    false

/-- Move one boundary layer from device `j+1` to device `j`. -/
def shiftLeftAt (counts : List Nat) (j : Nat) : List Nat :=
  match counts, j with
  | c0 :: c1 :: rest, 0 => (c0 + 1) :: (c1 - 1) :: rest
  | c :: rest, j + 1 => c :: shiftLeftAt rest j
  | cs, _ => cs

/-- One left-to-right sweep of adjacent shifts (`j = 0 .. n_dev - 2`). -/
def fixupSweepAux (layerBytes caps : List Nat) : Nat → List Nat → Bool → List Nat × Bool
  | 0, counts, moved => (counts, moved)
  | j + 1, counts, moved =>
    if canShiftAt layerBytes caps counts ((caps.length - 1) - (j + 1)) then
      fixupSweepAux layerBytes caps j
        (shiftLeftAt counts ((caps.length - 1) - (j + 1))) true
    else
      fixupSweepAux layerBytes caps j counts moved

def fixupSweep (layerBytes caps counts : List Nat) : List Nat × Bool :=
  fixupSweepAux layerBytes caps (caps.length - 1) counts false

/-- Bounded fix-up loop that stops early once a full sweep makes no move. -/
def fixupLoop (layerBytes caps : List Nat) : Nat → List Nat → List Nat
  | 0, counts => counts
  | fuel + 1, counts =>
    if (fixupSweep layerBytes caps counts).2 then
      fixupLoop layerBytes caps fuel (fixupSweep layerBytes caps counts).1
    else
      (fixupSweep layerBytes caps counts).1

/-- Full exact-arithmetic specification of `_split_layers_by_bytes`. -/
def splitLayersByBytes (layerBytes caps : List Nat) : List Nat :=
  if caps.length = 0 ∨ layerBytes.length = 0 then
    List.replicate caps.length 0
  else if listSum layerBytes = 0 ∨ listSum caps = 0 then
    evenSplit layerBytes.length caps.length
  else
    fixupLoop layerBytes caps (layerBytes.length * caps.length) (frontFill layerBytes caps)

/-! ## Helper Lemmas -/

private theorem evenSplit_length (nLay nDev : Nat) :
    (evenSplit nLay nDev).length = nDev := by
  unfold evenSplit
  split
  · simp_all
  · simp; omega

private theorem evenSplit_sum (nLay nDev : Nat) (hDev : nDev > 0) :
    listSum (evenSplit nLay nDev) = nLay := by
  unfold evenSplit
  have hne : nDev ≠ 0 := by omega
  simp only [hne, ↓reduceIte, listSum_append, listSum_replicate, listSum_cons, listSum_nil,
    Nat.add_zero]
  have hle : (nLay / nDev) * nDev ≤ nLay := Nat.div_mul_le_self nLay nDev
  have hmul : (nDev - 1) * (nLay / nDev) + (nLay / nDev) = (nLay / nDev) * nDev := by
    cases nDev with
    | zero => omega
    | succ k =>
      rw [Nat.add_sub_cancel, ← Nat.succ_mul, Nat.mul_comm]
  omega

private theorem takeForDevice_spec (totalBytes totalCap cap : Nat) :
    ∀ (acc : Nat) (ws : List Nat),
      acc ≤ cap →
      (takeForDevice totalBytes totalCap cap acc ws).1 +
        (takeForDevice totalBytes totalCap cap acc ws).2.length = ws.length ∧
      (takeForDevice totalBytes totalCap cap acc ws).2 =
        ws.drop (takeForDevice totalBytes totalCap cap acc ws).1 ∧
      acc + listSum (ws.take (takeForDevice totalBytes totalCap cap acc ws).1) ≤ cap := by
  intro acc ws
  induction ws generalizing acc with
  | nil =>
    intro hacc
    simp [takeForDevice, hacc]
  | cons w rest ih =>
    intro hacc
    unfold takeForDevice
    split
    · simp [hacc]
    · split
      · simp [hacc]
      · rename_i hle _
        have hacc' : acc + w ≤ cap := by omega
        have ⟨hlen, hdrop, hsum⟩ := ih (acc + w) hacc'
        refine ⟨?_, ?_, ?_⟩
        · simp only [List.length_cons]
          omega
        · simpa [List.drop_succ_cons] using hdrop
        · simp only [List.take_succ_cons, listSum_cons]
          omega

private theorem frontFillAux_length (totalBytes totalCap : Nat) :
    ∀ (caps rem : List Nat), (frontFillAux totalBytes totalCap caps rem).length = caps.length
  | [], _ => rfl
  | [_], _ => rfl
  | cap :: c :: cs, rem => by
    simp [frontFillAux, frontFillAux_length totalBytes totalCap (c :: cs)]

private theorem frontFillAux_sum (totalBytes totalCap : Nat) :
    ∀ (caps rem : List Nat), caps ≠ [] →
      listSum (frontFillAux totalBytes totalCap caps rem) = rem.length
  | [], _, h => absurd rfl h
  | [_], rem, _ => by simp [frontFillAux]
  | cap :: c :: cs, rem, _ => by
    simp only [frontFillAux, listSum_cons]
    have htake := takeForDevice_spec totalBytes totalCap cap 0 rem (Nat.zero_le _)
    have hih := frontFillAux_sum totalBytes totalCap (c :: cs)
      (takeForDevice totalBytes totalCap cap 0 rem).2 (by simp)
    omega

private theorem getD_cons_zero {α : Type} (x : α) (xs : List α) (d : α) :
    (x :: xs).getD 0 d = x := rfl

private theorem getD_cons_succ {α : Type} (x : α) (xs : List α) (j : Nat) (d : α) :
    (x :: xs).getD (j + 1) d = xs.getD j d := rfl

private theorem frontFillAux_front_caps (totalBytes totalCap : Nat) :
    ∀ (caps rem : List Nat) (j : Nat) (hj : j + 1 < caps.length),
      devBytes rem (frontFillAux totalBytes totalCap caps rem) j ≤ caps[j]'(by omega)
  | [], _, _, hj => by simp at hj
  | [_], _, _, hj => by simp at hj
  | cap :: c :: cs, rem, 0, _ => by
    simp only [frontFillAux, devBytes, devStart, List.take_zero, listSum_nil, List.drop_zero,
      getD_cons_zero, List.getElem_cons_zero]
    have htake := takeForDevice_spec totalBytes totalCap cap 0 rem (Nat.zero_le _)
    omega
  | cap :: c :: cs, rem, j + 1, hj => by
    simp only [frontFillAux, devBytes, devStart, List.take_succ_cons, listSum_cons,
      getD_cons_succ, List.getElem_cons_succ]
    have htake := takeForDevice_spec totalBytes totalCap cap 0 rem (Nat.zero_le _)
    have hdrop : rem.drop ((takeForDevice totalBytes totalCap cap 0 rem).1 +
        listSum ((frontFillAux totalBytes totalCap (c :: cs)
          (takeForDevice totalBytes totalCap cap 0 rem).2).take j)) =
        (takeForDevice totalBytes totalCap cap 0 rem).2.drop
          (listSum ((frontFillAux totalBytes totalCap (c :: cs)
            (takeForDevice totalBytes totalCap cap 0 rem).2).take j)) := by
      rw [htake.2.1, List.drop_drop, Nat.add_comm]
    rw [hdrop]
    have hj' : j + 1 < (c :: cs).length := by
      simp only [List.length_cons] at hj ⊢
      omega
    exact frontFillAux_front_caps totalBytes totalCap (c :: cs)
      (takeForDevice totalBytes totalCap cap 0 rem).2 j hj'

/-! ### Shift lemmas -/

private theorem shiftLeftAt_singleton (x j : Nat) : shiftLeftAt [x] j = [x] := by
  cases j <;> rfl

private theorem shiftLeftAt_length :
    ∀ (counts : List Nat) (j : Nat), (shiftLeftAt counts j).length = counts.length
  | [], _ => rfl
  | [x], j => by rw [shiftLeftAt_singleton]
  | _ :: _ :: _, 0 => rfl
  | _ :: c1 :: rest, j + 1 => by
    simp [shiftLeftAt, shiftLeftAt_length (c1 :: rest) j]

private theorem shiftLeftAt_sum :
    ∀ (counts : List Nat) (j : Nat) (hj : j + 1 < counts.length),
      counts[j + 1] > 0 →
      listSum (shiftLeftAt counts j) = listSum counts
  | [], _, hj, _ => by simp at hj
  | [_], _, hj, _ => by simp at hj
  | c0 :: c1 :: rest, 0, _, hpos => by
    simp only [List.getElem_cons_succ, List.getElem_cons_zero] at hpos
    simp only [shiftLeftAt, listSum_cons]
    omega
  | c0 :: c1 :: rest, j + 1, hj, hpos => by
    have hj' : j + 1 < (c1 :: rest).length := by
      simp only [List.length_cons] at hj ⊢; omega
    have hpos' : (c1 :: rest)[j + 1] > 0 := by simpa using hpos
    have hih := shiftLeftAt_sum (c1 :: rest) j hj' hpos'
    change c0 + listSum (shiftLeftAt (c1 :: rest) j) = c0 + listSum (c1 :: rest)
    rw [hih]

private theorem shiftLeftAt_getD_lt :
    ∀ (counts : List Nat) (j k : Nat), k < j →
      (shiftLeftAt counts j).getD k 0 = counts.getD k 0
  | [], _, _, _ => rfl
  | [x], j, _, _ => by rw [shiftLeftAt_singleton]
  | _ :: _ :: _, 0, _, hk => by omega
  | _ :: _ :: _, _ + 1, 0, _ => rfl
  | _ :: c1 :: rest, j + 1, k + 1, hk => by
    simp only [shiftLeftAt, getD_cons_succ]
    exact shiftLeftAt_getD_lt (c1 :: rest) j k (by omega)

private theorem shiftLeftAt_getD_eq :
    ∀ (counts : List Nat) (j : Nat), j + 1 < counts.length →
      (shiftLeftAt counts j).getD j 0 = counts.getD j 0 + 1
  | [], _, hj => by simp at hj
  | [_], _, hj => by simp at hj
  | _ :: _ :: _, 0, _ => rfl
  | _ :: c1 :: rest, j + 1, hj => by
    have hj' : j + 1 < (c1 :: rest).length := by
      simp only [List.length_cons] at hj ⊢; omega
    simp only [shiftLeftAt, getD_cons_succ]
    exact shiftLeftAt_getD_eq (c1 :: rest) j hj'

private theorem shiftLeftAt_getD_succ :
    ∀ (counts : List Nat) (j : Nat), j + 1 < counts.length →
      (shiftLeftAt counts j).getD (j + 1) 0 = counts.getD (j + 1) 0 - 1
  | [], _, hj => by simp at hj
  | [_], _, hj => by simp at hj
  | _ :: _ :: _, 0, _ => rfl
  | _ :: c1 :: rest, j + 1, hj => by
    have hj' : j + 1 < (c1 :: rest).length := by
      simp only [List.length_cons] at hj ⊢; omega
    simp only [shiftLeftAt, getD_cons_succ]
    exact shiftLeftAt_getD_succ (c1 :: rest) j hj'

private theorem shiftLeftAt_getD_gt :
    ∀ (counts : List Nat) (j k : Nat), k > j + 1 →
      (shiftLeftAt counts j).getD k 0 = counts.getD k 0
  | [], _, _, _ => rfl
  | [x], j, _, _ => by rw [shiftLeftAt_singleton]
  | _ :: _ :: _, 0, 0, hk => by omega
  | _ :: _ :: _, 0, 1, hk => by omega
  | _ :: _ :: _, 0, _ + 2, _ => rfl
  | _ :: c1 :: rest, j + 1, 0, hk => by omega
  | _ :: c1 :: rest, j + 1, k + 1, hk => by
    simp only [shiftLeftAt, getD_cons_succ]
    exact shiftLeftAt_getD_gt (c1 :: rest) j k (by omega)

private theorem shiftLeftAt_devStart_le :
    ∀ (counts : List Nat) (j k : Nat), k ≤ j →
      devStart (shiftLeftAt counts j) k = devStart counts k
  | [], _, _, _ => rfl
  | [x], j, _, _ => by rw [shiftLeftAt_singleton]
  | _ :: _ :: _, 0, 0, _ => rfl
  | _ :: _ :: _, 0, _ + 1, hk => by omega
  | _ :: _ :: _, _ + 1, 0, _ => rfl
  | c0 :: c1 :: rest, j + 1, k + 1, hk => by
    have hih := shiftLeftAt_devStart_le (c1 :: rest) j k (by omega)
    change c0 + devStart (shiftLeftAt (c1 :: rest) j) k = c0 + devStart (c1 :: rest) k
    rw [hih]

private theorem shiftLeftAt_devStart_succ :
    ∀ (counts : List Nat) (j : Nat), j + 1 < counts.length →
      devStart (shiftLeftAt counts j) (j + 1) = devStart counts (j + 1) + 1
  | [], _, hj => by simp at hj
  | [_], _, hj => by simp at hj
  | c0 :: c1 :: rest, 0, _ => by
    simp [shiftLeftAt, devStart]
  | c0 :: c1 :: rest, j + 1, hj => by
    have hj' : j + 1 < (c1 :: rest).length := by
      simp only [List.length_cons] at hj ⊢; omega
    have hih := shiftLeftAt_devStart_succ (c1 :: rest) j hj'
    change c0 + devStart (shiftLeftAt (c1 :: rest) j) (j + 1) =
      c0 + devStart (c1 :: rest) (j + 1) + 1
    omega

private theorem shiftLeftAt_devStart_gt :
    ∀ (counts : List Nat) (j k : Nat) (hj : j + 1 < counts.length),
      counts[j + 1] > 0 → k > j + 1 →
      devStart (shiftLeftAt counts j) k = devStart counts k
  | [], _, _, hj, _, _ => by simp at hj
  | [_], _, _, hj, _, _ => by simp at hj
  | c0 :: c1 :: rest, 0, 0, _, _, hk => by omega
  | c0 :: c1 :: rest, 0, 1, _, _, hk => by omega
  | c0 :: c1 :: rest, 0, k + 2, _, hpos, _ => by
    simp only [List.getElem_cons_succ, List.getElem_cons_zero] at hpos
    simp only [shiftLeftAt, devStart, List.take_succ_cons, listSum_cons]
    omega
  | c0 :: c1 :: rest, j + 1, 0, _, _, hk => by omega
  | c0 :: c1 :: rest, j + 1, k + 1, hj, hpos, hk => by
    have hj' : j + 1 < (c1 :: rest).length := by
      simp only [List.length_cons] at hj ⊢; omega
    have hpos' : (c1 :: rest)[j + 1] > 0 := by simpa using hpos
    have hih := shiftLeftAt_devStart_gt (c1 :: rest) j k hj' hpos' (by omega)
    change c0 + devStart (shiftLeftAt (c1 :: rest) j) k = c0 + devStart (c1 :: rest) k
    rw [hih]

private theorem getD_eq_getElem {xs : List Nat} {i : Nat} (hi : i < xs.length) :
    xs.getD i 0 = xs[i] := by
  simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]

private theorem devStart_succ_eq (counts : List Nat) (j : Nat) (hj : j < counts.length) :
    devStart counts (j + 1) = devStart counts j + counts.getD j 0 := by
  induction counts generalizing j with
  | nil => simp at hj
  | cons c cs ih =>
    cases j with
    | zero => simp [devStart]
    | succ j =>
      have hj' : j < cs.length := by
        simp only [List.length_cons] at hj; omega
      have hih := ih j hj'
      change c + devStart cs (j + 1) = (c + devStart cs j) + cs.getD j 0
      omega

private theorem listSum_take_succ_getElem (xs : List Nat) (n : Nat) (h : n < xs.length) :
    listSum (xs.take (n + 1)) = listSum (xs.take n) + xs[n] := by
  rw [List.take_succ_eq_append_getElem h, listSum_append, listSum_cons, listSum_nil, Nat.add_zero]

private theorem listSum_drop_take_succ (xs : List Nat) (s c : Nat) (h : s + c < xs.length) :
    listSum ((xs.drop s).take (c + 1)) = listSum ((xs.drop s).take c) + xs[s + c] := by
  have hlt : c < (xs.drop s).length := by simp; omega
  rw [listSum_take_succ_getElem (xs.drop s) c hlt]
  simp

private theorem listSum_drop_succ_take_pred (xs : List Nat) (s c : Nat) (hc : c > 0) :
    listSum ((xs.drop (s + 1)).take (c - 1)) ≤ listSum ((xs.drop s).take c) := by
  cases c with
  | zero => omega
  | succ k =>
    cases hdrop : xs.drop s with
    | nil =>
      have hlen : xs.length ≤ s := by
        have := congrArg List.length hdrop
        simp at this
        omega
      have hdrop1 : xs.drop (s + 1) = [] := List.drop_eq_nil_of_le (by omega)
      simp [hdrop1]
    | cons y ys =>
      have hdrop1 : xs.drop (s + 1) = ys := by
        rw [← List.drop_drop, hdrop]
        rfl
      simp [hdrop1]

private theorem shiftLeftAt_preserves_front_caps
    (layerBytes caps counts : List Nat) (j : Nat)
    (hlen : counts.length = caps.length)
    (hshift : canShiftAt layerBytes caps counts j = true)
    (hfront : ∀ k (hk : k + 1 < caps.length), devBytes layerBytes counts k ≤ caps[k]'(by omega)) :
    ∀ k (hk : k + 1 < caps.length),
      devBytes layerBytes (shiftLeftAt counts j) k ≤ caps[k]'(by omega) := by
  unfold canShiftAt at hshift
  split at hshift
  · rename_i hbounds
    have hjc : j + 1 < counts.length := hbounds.1
    have hjcap : j + 1 < caps.length := hbounds.2
    cases hbound : layerBytes[devStart counts (j + 1)]? with
    | none => simp [hbound] at hshift
    | some w =>
      simp only [hbound, decide_eq_true_eq] at hshift
      obtain ⟨hpos, _hover, hfits⟩ := hshift
      have hblt : devStart counts (j + 1) < layerBytes.length := by
        match Nat.lt_or_ge (devStart counts (j + 1)) layerBytes.length with
        | Or.inl h => exact h
        | Or.inr hge =>
          have : layerBytes[devStart counts (j + 1)]? = none :=
            List.getElem?_eq_none hge
          rw [this] at hbound
          cases hbound
      have hw_eq : layerBytes[devStart counts (j + 1)] = w := by
        have := List.getElem?_eq_getElem hblt
        rw [this] at hbound
        exact Option.some.inj hbound
      intro k hk
      by_cases hlt : k < j
      · unfold devBytes
        rw [shiftLeftAt_devStart_le counts j k (by omega),
            shiftLeftAt_getD_lt counts j k hlt]
        exact hfront k hk
      · by_cases heq : k = j
        · subst heq
          unfold devBytes
          rw [shiftLeftAt_devStart_le counts k k (Nat.le_refl k),
              shiftLeftAt_getD_eq counts k hjc]
          have hds := devStart_succ_eq counts k (by omega)
          have hlt' : devStart counts k + counts.getD k 0 < layerBytes.length := by omega
          rw [listSum_drop_take_succ layerBytes (devStart counts k) (counts.getD k 0) hlt']
          have hw' : layerBytes[devStart counts k + counts.getD k 0] = w := by
            simpa [hds] using hw_eq
          rw [hw']
          exact hfits
        · by_cases hsucc : k = j + 1
          · subst hsucc
            unfold devBytes
            rw [shiftLeftAt_devStart_succ counts j hjc,
                shiftLeftAt_getD_succ counts j hjc]
            have hpos' : counts.getD (j + 1) 0 > 0 := by
              rw [getD_eq_getElem hjc]; exact hpos
            have hle := listSum_drop_succ_take_pred layerBytes
              (devStart counts (j + 1)) (counts.getD (j + 1) 0) hpos'
            exact Nat.le_trans hle (hfront (j + 1) hk)
          · have hgt : k > j + 1 := by omega
            unfold devBytes
            rw [shiftLeftAt_devStart_gt counts j k hjc hpos hgt,
                shiftLeftAt_getD_gt counts j k hgt]
            exact hfront k hk
  · cases hshift

/-! ### Potential-decrease lemmas for termination & fixpoint -/

private theorem weightedPotentialAux_shift :
    ∀ (idx : Nat) (counts : List Nat) (j : Nat) (hj : j + 1 < counts.length),
      counts[j + 1] > 0 →
      weightedPotentialAux idx (shiftLeftAt counts j) + 1 = weightedPotentialAux idx counts
  | _, [], _, hj, _ => by simp at hj
  | _, [_], _, hj, _ => by simp at hj
  | idx, c0 :: c1 :: rest, 0, _, hpos => by
    simp only [List.getElem_cons_succ, List.getElem_cons_zero] at hpos
    simp only [shiftLeftAt, weightedPotentialAux]
    have h1 : idx * (c0 + 1) = idx * c0 + idx := Nat.mul_succ idx c0
    have h2 : (idx + 1) * (c1 - 1) + (idx + 1) = (idx + 1) * c1 := by
      cases c1 with
      | zero => omega
      | succ k => simp [Nat.mul_succ]
    omega
  | idx, c0 :: c1 :: rest, j + 1, hj, hpos => by
    have hj' : j + 1 < (c1 :: rest).length := by
      simp only [List.length_cons] at hj ⊢; omega
    have hpos' : (c1 :: rest)[j + 1] > 0 := by simpa using hpos
    have hih := weightedPotentialAux_shift (idx + 1) (c1 :: rest) j hj' hpos'
    change idx * c0 + weightedPotentialAux (idx + 1) (shiftLeftAt (c1 :: rest) j) + 1 =
      idx * c0 + weightedPotentialAux (idx + 1) (c1 :: rest)
    omega

private theorem weightedPotential_shift (counts : List Nat) (j : Nat)
    (hj : j + 1 < counts.length) (hpos : counts[j + 1] > 0) :
    weightedPotential (shiftLeftAt counts j) + 1 = weightedPotential counts :=
  weightedPotentialAux_shift 0 counts j hj hpos

private theorem weightedPotentialAux_le :
    ∀ (idx : Nat) (counts : List Nat),
      weightedPotentialAux idx counts ≤ (idx + counts.length) * listSum counts
  | _, [] => by simp [weightedPotentialAux]
  | idx, c :: cs => by
    simp only [weightedPotentialAux, List.length_cons, listSum_cons]
    have hih := weightedPotentialAux_le (idx + 1) cs
    have h1 : idx * c ≤ (idx + (cs.length + 1)) * c :=
      Nat.mul_le_mul_right c (by omega)
    have h2 : (idx + 1 + cs.length) * listSum cs = (idx + (cs.length + 1)) * listSum cs := by
      congr 1; omega
    rw [Nat.mul_add]
    omega

private theorem canShiftAt_implies_pos (layerBytes caps counts : List Nat) (j : Nat)
    (h : canShiftAt layerBytes caps counts j = true) :
    ∃ (hj : j + 1 < counts.length), counts[j + 1] > 0 := by
  unfold canShiftAt at h
  split at h
  · rename_i hb
    cases hmem : layerBytes[devStart counts (j + 1)]? with
    | none => simp [hmem] at h
    | some w =>
      simp only [hmem, decide_eq_true_eq] at h
      exact ⟨hb.1, h.1⟩
  · cases h

/-! ### Sweep and loop invariant lemmas -/

private theorem fixupSweepAux_spec (layerBytes caps : List Nat) :
    ∀ (k : Nat) (hk : k ≤ caps.length - 1) (counts : List Nat) (moved : Bool),
      counts.length = caps.length →
      (∀ i (hi : i + 1 < caps.length), devBytes layerBytes counts i ≤ caps[i]'(by omega)) →
      (fixupSweepAux layerBytes caps k counts moved).1.length = caps.length ∧
      listSum (fixupSweepAux layerBytes caps k counts moved).1 = listSum counts ∧
      (∀ i (hi : i + 1 < caps.length),
        devBytes layerBytes (fixupSweepAux layerBytes caps k counts moved).1 i ≤ caps[i]'(by omega)) ∧
      ((fixupSweepAux layerBytes caps k counts moved).2 = false →
        moved = false ∧
        (fixupSweepAux layerBytes caps k counts moved).1 = counts ∧
        ∀ j, caps.length - 1 - k ≤ j → j < caps.length - 1 →
          canShiftAt layerBytes caps counts j = false) ∧
      (moved = false → (fixupSweepAux layerBytes caps k counts moved).2 = true →
        weightedPotential (fixupSweepAux layerBytes caps k counts moved).1 <
          weightedPotential counts) ∧
      (weightedPotential (fixupSweepAux layerBytes caps k counts moved).1 ≤
        weightedPotential counts) := by
  intro k
  induction k with
  | zero =>
    intro _ counts moved hlen hfront
    refine ⟨hlen, rfl, hfront, ?_, ?_, Nat.le_refl _⟩
    · intro hm
      refine ⟨hm, rfl, ?_⟩
      intro j hge hlt
      omega
    · intro hm1 hm2
      simp [fixupSweepAux] at hm2
      rw [hm1] at hm2
      cases hm2
  | succ k ih =>
    intro _hk counts moved hlen hfront
    unfold fixupSweepAux
    by_cases hcan : canShiftAt layerBytes caps counts ((caps.length - 1) - (k + 1)) = true
    · simp only [hcan, ↓reduceIte]
      obtain ⟨hj, hpos⟩ := canShiftAt_implies_pos layerBytes caps counts
        ((caps.length - 1) - (k + 1)) hcan
      have hlen' : (shiftLeftAt counts ((caps.length - 1) - (k + 1))).length = caps.length := by
        rw [shiftLeftAt_length, hlen]
      have hsum' : listSum (shiftLeftAt counts ((caps.length - 1) - (k + 1))) = listSum counts :=
        shiftLeftAt_sum counts ((caps.length - 1) - (k + 1)) hj hpos
      have hfront' := shiftLeftAt_preserves_front_caps layerBytes caps counts
        ((caps.length - 1) - (k + 1)) hlen hcan hfront
      have hpot' :
          weightedPotential (shiftLeftAt counts ((caps.length - 1) - (k + 1))) + 1 =
            weightedPotential counts :=
        weightedPotential_shift counts ((caps.length - 1) - (k + 1)) hj hpos
      have hres := ih (by omega) (shiftLeftAt counts ((caps.length - 1) - (k + 1))) true hlen' hfront'
      refine ⟨hres.1, by rw [hres.2.1, hsum'], hres.2.2.1, ?_, ?_, ?_⟩
      · intro hm
        have := (hres.2.2.2.1 hm).1
        cases this
      · intro _ _
        have := hres.2.2.2.2.2
        omega
      · have := hres.2.2.2.2.2
        omega
    · simp only [hcan]
      have hcanF : canShiftAt layerBytes caps counts ((caps.length - 1) - (k + 1)) = false := by
        cases h : canShiftAt layerBytes caps counts ((caps.length - 1) - (k + 1)) <;> simp_all
      have hres := ih (by omega) counts moved hlen hfront
      refine ⟨hres.1, hres.2.1, hres.2.2.1, ?_, hres.2.2.2.2.1, hres.2.2.2.2.2⟩
      intro hm
      have ⟨hm0, heq, hall⟩ := hres.2.2.2.1 hm
      refine ⟨hm0, heq, ?_⟩
      intro j hge hlt
      by_cases hj : j = (caps.length - 1) - (k + 1)
      · subst hj; exact hcanF
      · exact hall j (by omega) hlt

private theorem fixupSweep_spec (layerBytes caps counts : List Nat)
    (hlen : counts.length = caps.length)
    (hfront : ∀ i (hi : i + 1 < caps.length), devBytes layerBytes counts i ≤ caps[i]'(by omega)) :
    (fixupSweep layerBytes caps counts).1.length = caps.length ∧
    listSum (fixupSweep layerBytes caps counts).1 = listSum counts ∧
    (∀ i (hi : i + 1 < caps.length),
      devBytes layerBytes (fixupSweep layerBytes caps counts).1 i ≤ caps[i]'(by omega)) ∧
    ((fixupSweep layerBytes caps counts).2 = false →
      (fixupSweep layerBytes caps counts).1 = counts ∧
      ∀ j, j + 1 < caps.length → canShiftAt layerBytes caps counts j = false) ∧
    ((fixupSweep layerBytes caps counts).2 = true →
      weightedPotential (fixupSweep layerBytes caps counts).1 < weightedPotential counts) := by
  have h := fixupSweepAux_spec layerBytes caps (caps.length - 1) (Nat.le_refl _) counts false hlen hfront
  refine ⟨h.1, h.2.1, h.2.2.1, ?_, ?_⟩
  · intro hm
    have ⟨_, heq, hall⟩ := h.2.2.2.1 hm
    refine ⟨heq, ?_⟩
    intro j hj
    exact hall j (by omega) (by omega)
  · exact h.2.2.2.2.1 rfl

private theorem fixupLoop_spec (layerBytes caps : List Nat) :
    ∀ (fuel : Nat) (counts : List Nat),
      counts.length = caps.length →
      (∀ i (hi : i + 1 < caps.length), devBytes layerBytes counts i ≤ caps[i]'(by omega)) →
      (fixupLoop layerBytes caps fuel counts).length = caps.length ∧
      listSum (fixupLoop layerBytes caps fuel counts) = listSum counts ∧
      (∀ i (hi : i + 1 < caps.length),
        devBytes layerBytes (fixupLoop layerBytes caps fuel counts) i ≤ caps[i]'(by omega)) ∧
      (weightedPotential counts < fuel →
        ∀ j, j + 1 < caps.length →
          canShiftAt layerBytes caps (fixupLoop layerBytes caps fuel counts) j = false) := by
  intro fuel
  induction fuel with
  | zero =>
    intro counts hlen hfront
    refine ⟨hlen, rfl, hfront, ?_⟩
    intro hlt
    omega
  | succ fuel ih =>
    intro counts hlen hfront
    unfold fixupLoop
    have hs := fixupSweep_spec layerBytes caps counts hlen hfront
    cases hmoved : (fixupSweep layerBytes caps counts).2 with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      have ⟨heq, hall⟩ := hs.2.2.2.1 hmoved
      refine ⟨hs.1, hs.2.1, hs.2.2.1, ?_⟩
      intro _ j hj
      rw [heq]
      exact hall j hj
    | true =>
      simp only [↓reduceIte]
      have hpot := hs.2.2.2.2 hmoved
      have hih := ih (fixupSweep layerBytes caps counts).1 hs.1 hs.2.2.1
      refine ⟨hih.1, by rw [hih.2.1, hs.2.1], hih.2.2.1, ?_⟩
      intro hlt
      exact hih.2.2.2 (by omega)

/-! ## Main Public Theorems -/

/-- Theorem 1: Output length always equals the number of devices. -/
theorem split_length (layerBytes caps : List Nat) :
    (splitLayersByBytes layerBytes caps).length = caps.length := by
  unfold splitLayersByBytes
  split
  · simp
  · split
    · exact evenSplit_length layerBytes.length caps.length
    · have hlen : (frontFill layerBytes caps).length = caps.length :=
        frontFillAux_length (listSum layerBytes) (listSum caps) caps layerBytes
      have hfront : ∀ i (hi : i + 1 < caps.length),
          devBytes layerBytes (frontFill layerBytes caps) i ≤ caps[i]'(by omega) :=
        frontFillAux_front_caps (listSum layerBytes) (listSum caps) caps layerBytes
      exact (fixupLoop_spec layerBytes caps (layerBytes.length * caps.length)
        (frontFill layerBytes caps) hlen hfront).1

/-- Theorem 2: Partition conservation — counts sum to the total number of layers
    whenever there is at least one device. -/
theorem split_sum_layers (layerBytes caps : List Nat) (hDev : caps.length > 0) :
    listSum (splitLayersByBytes layerBytes caps) = layerBytes.length := by
  unfold splitLayersByBytes
  split
  · rename_i h
    rcases h with h0 | h0
    · omega
    · simp [h0, listSum_replicate]
  · have hne' : caps ≠ [] := by intro he; simp [he] at hDev
    split
    · exact evenSplit_sum layerBytes.length caps.length hDev
    · have hlen : (frontFill layerBytes caps).length = caps.length :=
        frontFillAux_length (listSum layerBytes) (listSum caps) caps layerBytes
      have hsum : listSum (frontFill layerBytes caps) = layerBytes.length :=
        frontFillAux_sum (listSum layerBytes) (listSum caps) caps layerBytes hne'
      have hfront : ∀ i (hi : i + 1 < caps.length),
          devBytes layerBytes (frontFill layerBytes caps) i ≤ caps[i]'(by omega) :=
        frontFillAux_front_caps (listSum layerBytes) (listSum caps) caps layerBytes
      have hloop := fixupLoop_spec layerBytes caps (layerBytes.length * caps.length)
        (frontFill layerBytes caps) hlen hfront
      rw [hloop.2.1, hsum]

/-- Theorem 3: Non-degenerate positive count — for `n_dev > 0` and `n_lay > 0`,
    at least one device receives a positive layer count (never all zeros). -/
theorem split_degenerate_nonzero (layerBytes caps : List Nat)
    (hDev : caps.length > 0) (hLay : layerBytes.length > 0) :
    ∃ c ∈ splitLayersByBytes layerBytes caps, c > 0 := by
  have hsum : listSum (splitLayersByBytes layerBytes caps) = layerBytes.length :=
    split_sum_layers layerBytes caps hDev
  exact exists_pos_of_listSum_pos (by omega)

/-- Theorem 4: After front-fill, every non-last device respects its byte cap. -/
theorem frontFill_front_caps (layerBytes caps : List Nat)
    (j : Nat) (hj : j + 1 < caps.length) :
    devBytes layerBytes (frontFill layerBytes caps) j ≤ caps[j]'(by omega) :=
  frontFillAux_front_caps (listSum layerBytes) (listSum caps) caps layerBytes j hj

/-- Theorem 5: Fix-up preserves length, layer sum, and non-last device caps. -/
theorem fixup_preserves_invariants (layerBytes caps counts : List Nat) (fuel : Nat)
    (hlen : counts.length = caps.length)
    (hfront : ∀ i (hi : i + 1 < caps.length), devBytes layerBytes counts i ≤ caps[i]'(by omega)) :
    (fixupLoop layerBytes caps fuel counts).length = caps.length ∧
    listSum (fixupLoop layerBytes caps fuel counts) = listSum counts ∧
    (∀ i (hi : i + 1 < caps.length),
      devBytes layerBytes (fixupLoop layerBytes caps fuel counts) i ≤ caps[i]'(by omega)) := by
  have h := fixupLoop_spec layerBytes caps fuel counts hlen hfront
  exact ⟨h.1, h.2.1, h.2.2.1⟩

/-- Helper: Strict bound `weightedPotential counts < listSum counts * counts.length`
    whenever `listSum counts > 0`, because every index is strictly less than
    `counts.length`. -/
private theorem weightedPotentialAux_lt :
    ∀ (idx : Nat) (counts : List Nat),
      listSum counts > 0 →
      weightedPotentialAux idx counts < (idx + counts.length) * listSum counts
  | _, [], h => by simp at h
  | idx, c :: cs, h => by
    simp only [weightedPotentialAux, List.length_cons, listSum_cons]
    by_cases hcs : listSum cs > 0
    · have hih := weightedPotentialAux_lt (idx + 1) cs hcs
      have h1 : idx * c ≤ (idx + (cs.length + 1)) * c :=
        Nat.mul_le_mul_right c (by omega)
      have h2 : (idx + 1 + cs.length) * listSum cs = (idx + (cs.length + 1)) * listSum cs := by
        congr 1; omega
      rw [Nat.mul_add]
      omega
    · have hcs0 : listSum cs = 0 := by omega
      have hcpos : c > 0 := by simp [hcs0] at h; omega
      have hw0 : weightedPotentialAux (idx + 1) cs = 0 := by
        have hle := weightedPotentialAux_le (idx + 1) cs
        simp [hcs0] at hle
        exact hle
      rw [hw0, hcs0, Nat.add_zero, Nat.add_zero]
      exact Nat.mul_lt_mul_of_pos_right (by omega) hcpos

private theorem fixupSweepAux_noShift (layerBytes caps counts : List Nat)
    (hnoShift : ∀ j, j + 1 < caps.length → canShiftAt layerBytes caps counts j = false) :
    ∀ (k : Nat), k ≤ caps.length - 1 →
      fixupSweepAux layerBytes caps k counts false = (counts, false)
  | 0, _ => rfl
  | k + 1, _hk => by
    unfold fixupSweepAux
    have hfalse := hnoShift ((caps.length - 1) - (k + 1)) (by omega)
    simp only [hfalse, Bool.false_eq_true, ↓reduceIte]
    exact fixupSweepAux_noShift layerBytes caps counts hnoShift k (by omega)

/-- Theorem 6: Fix-up terminates at a true fixpoint within `n_lay * n_dev` steps
    (a further sweep leaves the assignment unchanged). -/
theorem fixup_terminates_and_stable (layerBytes caps : List Nat)
    (hDev : caps.length > 0) (hLay : layerBytes.length > 0) :
    fixupSweep layerBytes caps
      (fixupLoop layerBytes caps (layerBytes.length * caps.length) (frontFill layerBytes caps)) =
    (fixupLoop layerBytes caps (layerBytes.length * caps.length) (frontFill layerBytes caps),
      false) := by
  have hne : caps ≠ [] := by intro he; simp [he] at hDev
  have hlen : (frontFill layerBytes caps).length = caps.length :=
    frontFillAux_length (listSum layerBytes) (listSum caps) caps layerBytes
  have hsum : listSum (frontFill layerBytes caps) = layerBytes.length :=
    frontFillAux_sum (listSum layerBytes) (listSum caps) caps layerBytes hne
  have hfront := frontFill_front_caps layerBytes caps
  have hpot : weightedPotential (frontFill layerBytes caps) < layerBytes.length * caps.length := by
    have hlt := weightedPotentialAux_lt 0 (frontFill layerBytes caps) (by omega)
    simp only [Nat.zero_add, hlen, hsum] at hlt
    rw [Nat.mul_comm]
    exact hlt
  have hloop := fixupLoop_spec layerBytes caps (layerBytes.length * caps.length)
    (frontFill layerBytes caps) hlen hfront
  have hnoShift := hloop.2.2.2 hpot
  exact fixupSweepAux_noShift layerBytes caps _ hnoShift (caps.length - 1) (Nat.le_refl _)

/-- Theorem 7: Local optimality at fixpoint — for non-degenerate inputs, every
    non-last device respects its cap, and no overloaded device `j+1` can shift
    its boundary layer onto device `j` within `caps[j]`. -/
theorem fixup_local_optimality (layerBytes caps : List Nat)
    (hDev : caps.length > 0) (hLay : layerBytes.length > 0)
    (hBytes : listSum layerBytes > 0) (hCaps : listSum caps > 0) :
    (∀ j (hj : j + 1 < caps.length),
      devBytes layerBytes (splitLayersByBytes layerBytes caps) j ≤ caps[j]'(by omega)) ∧
    (∀ j, j + 1 < caps.length →
      canShiftAt layerBytes caps (splitLayersByBytes layerBytes caps) j = false) := by
  have hne : caps ≠ [] := by intro he; simp [he] at hDev
  have h1 : ¬(caps.length = 0 ∨ layerBytes.length = 0) := by omega
  have h2 : ¬(listSum layerBytes = 0 ∨ listSum caps = 0) := by omega
  simp only [splitLayersByBytes, h1, h2, ↓reduceIte]
  have hlen : (frontFill layerBytes caps).length = caps.length :=
    frontFillAux_length (listSum layerBytes) (listSum caps) caps layerBytes
  have hsum : listSum (frontFill layerBytes caps) = layerBytes.length :=
    frontFillAux_sum (listSum layerBytes) (listSum caps) caps layerBytes hne
  have hfront := frontFill_front_caps layerBytes caps
  have hpot : weightedPotential (frontFill layerBytes caps) < layerBytes.length * caps.length := by
    have hlt := weightedPotentialAux_lt 0 (frontFill layerBytes caps) (by omega)
    simp only [Nat.zero_add, hlen, hsum] at hlt
    rw [Nat.mul_comm]
    exact hlt
  have hloop := fixupLoop_spec layerBytes caps (layerBytes.length * caps.length)
    (frontFill layerBytes caps) hlen hfront
  exact ⟨hloop.2.2.1, hloop.2.2.2 hpot⟩

end AutoTunerFormal.TensorSplit
