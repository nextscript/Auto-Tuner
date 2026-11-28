/-!
# AutoTunerFormal.Basic

Shared exact-arithmetic helpers and list lemmas used across all formal
verification modules of Auto-Tuner.
-/

namespace AutoTunerFormal

/-- Sum of a list of natural numbers (tail-recursive via `List.foldl` or direct). -/
def listSum : List Nat → Nat
  | [] => 0
  | x :: xs => x + listSum xs

@[simp] theorem listSum_nil : listSum [] = 0 := rfl
@[simp] theorem listSum_cons (x : Nat) (xs : List Nat) :
    listSum (x :: xs) = x + listSum xs := rfl

theorem listSum_append (xs ys : List Nat) :
    listSum (xs ++ ys) = listSum xs + listSum ys := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp [ih, Nat.add_assoc]

theorem listSum_replicate (n v : Nat) :
    listSum (List.replicate n v) = n * v := by
  induction n with
  | zero => simp
  | succ n ih =>
    simp [List.replicate_succ, ih, Nat.succ_mul, Nat.add_comm]

theorem listSum_take_add_drop (xs : List Nat) (k : Nat) :
    listSum (xs.take k) + listSum (xs.drop k) = listSum xs := by
  rw [← listSum_append, List.take_append_drop]

theorem mem_le_listSum {x : Nat} {xs : List Nat} (h : x ∈ xs) :
    x ≤ listSum xs := by
  induction xs with
  | nil => cases h
  | cons y ys ih =>
    simp only [List.mem_cons] at h
    rcases h with rfl | hmem
    · simp
    · have := ih hmem
      simp; omega

theorem listSum_pos_of_mem_pos {x : Nat} {xs : List Nat} (h : x ∈ xs) (hpos : 0 < x) :
    0 < listSum xs := by
  have := mem_le_listSum h
  omega

theorem exists_pos_of_listSum_pos {xs : List Nat} (h : 0 < listSum xs) :
    ∃ x ∈ xs, 0 < x := by
  induction xs with
  | nil => simp at h
  | cons y ys ih =>
    by_cases hy : 0 < y
    · exact ⟨y, by simp, hy⟩
    · have hy0 : y = 0 := by omega
      simp [hy0] at h
      obtain ⟨x, hx, hxpos⟩ := ih h
      exact ⟨x, List.mem_cons_of_mem y hx, hxpos⟩

/-- Smoke theorem confirming exact `Nat` budget arithmetic works cleanly. -/
theorem budget_fits_mono {used avail extra : Nat}
    (h : used + extra ≤ avail) : used ≤ avail := by
  omega

end AutoTunerFormal
