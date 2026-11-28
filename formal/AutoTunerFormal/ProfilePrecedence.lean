import AutoTunerFormal.Basic

/-!
# AutoTunerFormal.ProfilePrecedence

Formal specification and verification of:
- `performance_target.py:resolve_performance_target` (lines 260–283)
- `settings_loader.py:match_profile` (lines 313–406)

Proved properties:
1. `resolve_target_cli_wins` — valid CLI target beats profile and default.
2. `resolve_target_cli_invalid_delegates` — unknown/empty CLI target delegates to profile.
3. `resolve_target_profile_wins_over_default` — valid profile target beats default.
4. `resolve_target_fallback_balanced` — all-invalid inputs fall back to `balanced`.
5. `match_profile_blocked_arch_wins` — a blocked architecture profile is never masked
   by a generic filename pattern.
6. `match_profile_blocked_best_wins` — a blocked filename-matched profile is returned directly.
7. `match_profile_authoritative_arch_wins` — an `arch_authoritative` profile beats a
   non-blocked filename match whose `arch_fallback` does not include `arch`.
8. `match_profile_longest_pattern` — best filename match has maximum pattern length.
-/

namespace AutoTunerFormal.ProfilePrecedence

/-! ## 1. Performance Target Resolution (`performance_target.py`) -/

inductive PerfTargetName where
  | safe
  | balanced
  | throughput
  | lowVram
  deriving Repr, DecidableEq, BEq

def parseTarget (raw : Option String) : Option PerfTargetName :=
  match raw with
  | none => none
  | some s =>
    match s.trimAscii.toString.toLower with
    | "safe"       => some .safe
    | "balanced"   => some .balanced
    | "throughput" => some .throughput
    | "low_vram"   => some .lowVram
    | _            => none

/-- Exact mirror of `performance_target.resolve_performance_target`. -/
def resolvePerformanceTarget (cliChoice profileChoice defaultChoice : Option String) :
    PerfTargetName :=
  match parseTarget cliChoice with
  | some t => t
  | none =>
    match parseTarget profileChoice with
    | some t => t
    | none =>
      match parseTarget defaultChoice with
      | some t => t
      | none => .balanced

theorem resolve_target_cli_wins (cli prof deflt : Option String) (t : PerfTargetName)
    (h : parseTarget cli = some t) :
    resolvePerformanceTarget cli prof deflt = t := by
  simp [resolvePerformanceTarget, h]

theorem resolve_target_cli_invalid_delegates (cli prof deflt : Option String)
    (h : parseTarget cli = none) :
    resolvePerformanceTarget cli prof deflt = resolvePerformanceTarget none prof deflt := by
  unfold resolvePerformanceTarget
  rw [h]
  rfl

theorem resolve_target_profile_wins_over_default (cli prof deflt : Option String)
    (t : PerfTargetName) (hCli : parseTarget cli = none) (hProf : parseTarget prof = some t) :
    resolvePerformanceTarget cli prof deflt = t := by
  simp [resolvePerformanceTarget, hCli, hProf]

theorem resolve_target_fallback_balanced (cli prof deflt : Option String)
    (hCli : parseTarget cli = none) (hProf : parseTarget prof = none)
    (hDef : parseTarget deflt = none) :
    resolvePerformanceTarget cli prof deflt = .balanced := by
  simp [resolvePerformanceTarget, hCli, hProf, hDef]

/-! ## 2. Model Profile Matching (`settings_loader.py:match_profile`) -/

structure ProfileSpec where
  id : String
  patterns : List String
  archFallback : List String
  runtimeBlockReason : String := ""
  requiredRuntimeMarkers : List String := []
  archAuthoritative : Bool := false
  deriving Repr, DecidableEq, BEq

def builtinDefaultProfile : ProfileSpec :=
  { id := "builtin-default", patterns := [], archFallback := [] }

/-- Substring check matching Python's `pat in name_lower` (on pre-lowercased strings). -/
def hasSubstr (haystack needle : String) : Bool :=
  (haystack.splitOn needle).length > 1

def patMatches (nameLower pat : String) : Bool :=
  !pat.isEmpty && hasSubstr nameLower pat

def updateBest (p : ProfileSpec) (pat : String) (acc : Option (ProfileSpec × Nat)) :
    Option (ProfileSpec × Nat) :=
  match acc with
  | none => some (p, pat.length)
  | some (q, bestLen) => if pat.length > bestLen then some (p, pat.length) else some (q, bestLen)

/-- Scan all patterns of one profile, updating `(best, bestLen)`. -/
def scanPatterns (nameLower : String) (p : ProfileSpec) :
    List String → Option (ProfileSpec × Nat) → Option (ProfileSpec × Nat)
  | [], acc => acc
  | pat :: rest, acc =>
    scanPatterns nameLower p rest
      (if patMatches nameLower pat then updateBest p pat acc else acc)

/-- Pass 1: find longest-pattern match and first generic fallback (`patterns = [] ∧ archFallback = []`). -/
def passOne (nameLower : String) :
    List ProfileSpec → Option (ProfileSpec × Nat) → Option ProfileSpec →
    Option (ProfileSpec × Nat) × Option ProfileSpec
  | [], best, fb => (best, fb)
  | p :: rest, best, fb =>
    if p.patterns.isEmpty then
      passOne nameLower rest best (if fb.isNone && p.archFallback.isEmpty then some p else fb)
    else
      passOne nameLower rest (scanPatterns nameLower p p.patterns best) fb

/-- Find the first profile in `profiles` satisfying `pred`. -/
def findFirstProfile (pred : ProfileSpec → Bool) : List ProfileSpec → Option ProfileSpec
  | [] => none
  | p :: rest => if pred p then some p else findFirstProfile pred rest

def normArch (arch : String) : String :=
  arch.trimAscii.toString.toLower

def isBlockedForArch (archLower : String) (p : ProfileSpec) : Bool :=
  !p.runtimeBlockReason.isEmpty && p.archFallback.contains archLower

def isAuthoritativeForArch (archLower : String) (p : ProfileSpec) : Bool :=
  p.archAuthoritative && p.archFallback.contains archLower

/-- Core profile resolver on already-lowercased `nameLower` and normalized `archLower`. -/
def matchProfileCore (nameLower : String) (profiles : List ProfileSpec) (archLower : String) :
    ProfileSpec :=
  match (if archLower.isEmpty then none else findFirstProfile (isBlockedForArch archLower) profiles) with
  | some p => p
  | none =>
    match (passOne nameLower profiles none none).1 with
    | some (best, _) =>
      if !best.runtimeBlockReason.isEmpty then
        best
      else if !best.requiredRuntimeMarkers.isEmpty && !archLower.isEmpty &&
              !best.archFallback.contains archLower then
        match findFirstProfile (fun p => p.archFallback.contains archLower) profiles with
        | some p => p
        | none =>
          match findFirstProfile (isAuthoritativeForArch archLower) profiles with
          | some p => p
          | none => best
      else if !archLower.isEmpty && !best.archFallback.contains archLower then
        match findFirstProfile (isAuthoritativeForArch archLower) profiles with
        | some p => p
        | none => best
      else
        best
    | none =>
      match (if archLower.isEmpty then none
             else findFirstProfile (fun p => p.archFallback.contains archLower) profiles) with
      | some p => p
      | none =>
        match (passOne nameLower profiles none none).2 with
        | some fb => fb
        | none => builtinDefaultProfile

/-- Exact mirror of `settings_loader.match_profile`. -/
def matchProfile (modelName : String) (profiles : List ProfileSpec) (arch : String := "") :
    ProfileSpec :=
  matchProfileCore modelName.toLower profiles (normArch arch)

/-! ### Helper Lemmas -/

private theorem findFirstProfile_some_of_mem (pred : ProfileSpec → Bool) :
    ∀ (ps : List ProfileSpec) (p : ProfileSpec),
      p ∈ ps → pred p = true → ∃ q, findFirstProfile pred ps = some q ∧ pred q = true ∧ q ∈ ps
  | [], _, hmem, _ => by cases hmem
  | x :: xs, p, hmem, hp => by
    unfold findFirstProfile
    cases hx : pred x with
    | true => exact ⟨x, by simp, hx, by simp⟩
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      simp only [List.mem_cons] at hmem
      rcases hmem with rfl | hmem'
      · rw [hx] at hp; cases hp
      · obtain ⟨q, hq, hpred, hqmem⟩ := findFirstProfile_some_of_mem pred xs p hmem' hp
        exact ⟨q, hq, hpred, List.mem_cons_of_mem x hqmem⟩

private theorem findFirstProfile_mem (pred : ProfileSpec → Bool) :
    ∀ (ps : List ProfileSpec) (q : ProfileSpec),
      findFirstProfile pred ps = some q → q ∈ ps ∧ pred q = true
  | [], _, h => by simp [findFirstProfile] at h
  | x :: xs, q, h => by
    unfold findFirstProfile at h
    cases hx : pred x with
    | true =>
      simp only [hx, ↓reduceIte] at h
      have heq := Option.some.inj h
      subst heq
      exact ⟨by simp, hx⟩
    | false =>
      simp only [hx, Bool.false_eq_true, ↓reduceIte] at h
      have ⟨hm, hp⟩ := findFirstProfile_mem pred xs q h
      exact ⟨List.mem_cons_of_mem x hm, hp⟩

private theorem updateBest_isSome (p : ProfileSpec) (pat : String) (acc : Option (ProfileSpec × Nat)) :
    ∃ r, updateBest p pat acc = some r := by
  cases acc with
  | none => exact ⟨(p, pat.length), rfl⟩
  | some pair =>
    rcases pair with ⟨q, bestLen⟩
    simp only [updateBest]
    split
    · exact ⟨(p, pat.length), rfl⟩
    · exact ⟨(q, bestLen), rfl⟩

private theorem updateBest_ge (p : ProfileSpec) (pat : String)
    (acc : Option (ProfileSpec × Nat)) (q : ProfileSpec) (len : Nat)
    (h : updateBest p pat acc = some (q, len)) :
    pat.length ≤ len ∧ (∀ q0 len0, acc = some (q0, len0) → len0 ≤ len) := by
  cases acc with
  | none =>
    simp only [updateBest] at h
    have hlen : pat.length = len := congrArg Prod.snd (Option.some.inj h)
    exact ⟨by omega, fun _ _ ha => by cases ha⟩
  | some pair =>
    rcases pair with ⟨q1, l1⟩
    simp only [updateBest] at h
    split at h
    · rename_i hgt
      have hlen : pat.length = len := congrArg Prod.snd (Option.some.inj h)
      refine ⟨by omega, ?_⟩
      intro q0 len0 ha
      have hl : l1 = len0 := congrArg Prod.snd (Option.some.inj ha)
      omega
    · rename_i hng
      have hlen : l1 = len := congrArg Prod.snd (Option.some.inj h)
      refine ⟨by omega, ?_⟩
      intro q0 len0 ha
      have hl : l1 = len0 := congrArg Prod.snd (Option.some.inj ha)
      omega

private theorem scanPatterns_isSome_of_acc (nameLower : String) (p : ProfileSpec) :
    ∀ (pats : List String) (acc : Option (ProfileSpec × Nat)),
      acc.isSome = true → (scanPatterns nameLower p pats acc).isSome = true
  | [], _, ha => ha
  | pat :: rest, acc, ha => by
    unfold scanPatterns
    apply scanPatterns_isSome_of_acc nameLower p rest
    cases hm : patMatches nameLower pat with
    | false => simpa using ha
    | true =>
      obtain ⟨r, hr⟩ := updateBest_isSome p pat acc
      simp [hr]

private theorem scanPatterns_isSome_of_mem (nameLower : String) (p : ProfileSpec) :
    ∀ (pats : List String) (acc : Option (ProfileSpec × Nat)) (pat : String),
      pat ∈ pats → patMatches nameLower pat = true →
      (scanPatterns nameLower p pats acc).isSome = true
  | [], _, _, hmem, _ => by cases hmem
  | x :: xs, acc, pat, hmem, hm => by
    unfold scanPatterns
    simp only [List.mem_cons] at hmem
    rcases hmem with rfl | hmem'
    · apply scanPatterns_isSome_of_acc nameLower p xs
      obtain ⟨r, hr⟩ := updateBest_isSome p pat acc
      simp [hm, hr]
    · exact scanPatterns_isSome_of_mem nameLower p xs _ pat hmem' hm

private theorem scanPatterns_ge_acc (nameLower : String) (p : ProfileSpec) :
    ∀ (pats : List String) (acc : Option (ProfileSpec × Nat)) (q : ProfileSpec) (len : Nat),
      scanPatterns nameLower p pats acc = some (q, len) →
      (∀ q0 len0, acc = some (q0, len0) → len0 ≤ len) ∧
      (∀ pat ∈ pats, patMatches nameLower pat = true → pat.length ≤ len)
  | [], acc, q, len, h => by
    simp only [scanPatterns] at h
    refine ⟨?_, fun _ hm _ => by cases hm⟩
    intro q0 len0 ha
    rw [ha] at h
    have hlen : len0 = len := congrArg Prod.snd (Option.some.inj h)
    omega
  | pat :: rest, acc, q, len, h => by
    unfold scanPatterns at h
    have hih := scanPatterns_ge_acc nameLower p rest
      (if patMatches nameLower pat then updateBest p pat acc else acc) q len h
    refine ⟨?_, ?_⟩
    · intro q0 len0 ha
      cases hm : patMatches nameLower pat with
      | false =>
        simp only [hm, Bool.false_eq_true, ↓reduceIte] at hih
        exact hih.1 q0 len0 ha
      | true =>
        simp only [hm, ↓reduceIte] at hih
        obtain ⟨⟨q1, l1⟩, hu⟩ := updateBest_isSome p pat acc
        have hle1 := hih.1 q1 l1 hu
        have hle0 := (updateBest_ge p pat acc q1 l1 hu).2 q0 len0 ha
        omega
    · intro pat' hmem hmatch
      simp only [List.mem_cons] at hmem
      rcases hmem with rfl | hmem'
      · simp only [hmatch, ↓reduceIte] at hih
        obtain ⟨⟨q1, l1⟩, hu⟩ := updateBest_isSome p pat' acc
        have hle1 := hih.1 q1 l1 hu
        have hlep := (updateBest_ge p pat' acc q1 l1 hu).1
        omega
      · exact hih.2 pat' hmem' hmatch

private theorem passOne_ge_best (nameLower : String) :
    ∀ (ps : List ProfileSpec) (best : Option (ProfileSpec × Nat)) (fb : Option ProfileSpec)
      (q : ProfileSpec) (len : Nat),
      (passOne nameLower ps best fb).1 = some (q, len) →
      (∀ q0 len0, best = some (q0, len0) → len0 ≤ len) ∧
      (∀ p ∈ ps, ∀ pat ∈ p.patterns, patMatches nameLower pat = true → pat.length ≤ len)
  | [], best, fb, q, len, h => by
    simp only [passOne] at h
    refine ⟨?_, fun _ hm => by cases hm⟩
    intro q0 len0 hb
    rw [hb] at h
    have hlen : len0 = len := congrArg Prod.snd (Option.some.inj h)
    omega
  | p :: rest, best, fb, q, len, h => by
    unfold passOne at h
    split at h
    · rename_i hempty
      have hih := passOne_ge_best nameLower rest best _ q len h
      refine ⟨hih.1, ?_⟩
      intro p' hp' pat hpat hmatch
      simp only [List.mem_cons] at hp'
      rcases hp' with rfl | hp''
      · simp only [List.isEmpty_iff] at hempty
        rw [hempty] at hpat; cases hpat
      · exact hih.2 p' hp'' pat hpat hmatch
    · have hih := passOne_ge_best nameLower rest (scanPatterns nameLower p p.patterns best) fb q len h
      cases hs : scanPatterns nameLower p p.patterns best with
      | none =>
        refine ⟨?_, ?_⟩
        · intro q0 len0 hb
          have hsome := scanPatterns_isSome_of_acc nameLower p p.patterns best (by simp [hb])
          rw [hs] at hsome; cases hsome
        · intro p' hp' pat hpat hmatch
          simp only [List.mem_cons] at hp'
          rcases hp' with rfl | hp''
          · have hsome := scanPatterns_isSome_of_mem nameLower p' p'.patterns best pat hpat hmatch
            rw [hs] at hsome; cases hsome
          · exact hih.2 p' hp'' pat hpat hmatch
      | some pair =>
        rcases pair with ⟨q1, len1⟩
        have hsc := scanPatterns_ge_acc nameLower p p.patterns best q1 len1 hs
        have hle1 : len1 ≤ len := hih.1 q1 len1 hs
        refine ⟨?_, ?_⟩
        · intro q0 len0 hb
          have := hsc.1 q0 len0 hb
          omega
        · intro p' hp' pat hpat hmatch
          simp only [List.mem_cons] at hp'
          rcases hp' with rfl | hp''
          · have := hsc.2 pat hpat hmatch
            omega
          · exact hih.2 p' hp'' pat hpat hmatch

/-! ## Main Public Theorems for `matchProfile` -/

/-- Theorem 5: A blocked architecture profile is NEVER masked by any filename pattern. -/
theorem match_profile_blocked_arch_wins (modelName : String) (profiles : List ProfileSpec)
    (arch : String) (p : ProfileSpec)
    (hArch : (normArch arch).isEmpty = false)
    (hMem : p ∈ profiles)
    (hBlock : isBlockedForArch (normArch arch) p = true) :
    matchProfile modelName profiles arch ∈ profiles ∧
    isBlockedForArch (normArch arch) (matchProfile modelName profiles arch) = true := by
  obtain ⟨q, hq, hqPred, hqMem⟩ :=
    findFirstProfile_some_of_mem (isBlockedForArch (normArch arch)) profiles p hMem hBlock
  unfold matchProfile matchProfileCore
  simp only [hArch, Bool.false_eq_true, ↓reduceIte, hq]
  exact ⟨hqMem, hqPred⟩

/-- Theorem 6: A blocked filename-matched profile is returned directly when no
    architecture-level block fired first. -/
theorem match_profile_blocked_best_wins (modelName : String) (profiles : List ProfileSpec)
    (arch : String) (best : ProfileSpec) (bestLen : Nat)
    (hNoBlockedArch : ∀ p ∈ profiles, isBlockedForArch (normArch arch) p = false)
    (hBest : (passOne modelName.toLower profiles none none).1 = some (best, bestLen))
    (hBestBlocked : (!best.runtimeBlockReason.isEmpty) = true) :
    matchProfile modelName profiles arch = best := by
  have hBlockedNone :
      (if (normArch arch).isEmpty then none
       else findFirstProfile (isBlockedForArch (normArch arch)) profiles) = none := by
    split
    · rfl
    · cases hf : findFirstProfile (isBlockedForArch (normArch arch)) profiles with
      | none => rfl
      | some q =>
        have ⟨hm, hp⟩ := findFirstProfile_mem _ profiles q hf
        rw [hNoBlockedArch q hm] at hp; cases hp
  unfold matchProfile matchProfileCore
  rw [hBlockedNone]
  simp only [hBest, hBestBlocked, ↓reduceIte]

/-- Theorem 7: Authoritative architecture profile overrides a non-blocked filename match
    whose `archFallback` does not include `arch`. -/
theorem match_profile_authoritative_arch_wins (modelName : String) (profiles : List ProfileSpec)
    (arch : String) (best authP : ProfileSpec) (bestLen : Nat)
    (hArch : (normArch arch).isEmpty = false)
    (hNoBlockedArch : ∀ p ∈ profiles, isBlockedForArch (normArch arch) p = false)
    (hBest : (passOne modelName.toLower profiles none none).1 = some (best, bestLen))
    (hBestNotBlocked : best.runtimeBlockReason.isEmpty = true)
    (hBestNoMarkers : best.requiredRuntimeMarkers.isEmpty = true)
    (hBestNoArch : best.archFallback.contains (normArch arch) = false)
    (hAuthMem : authP ∈ profiles)
    (hAuth : isAuthoritativeForArch (normArch arch) authP = true) :
    matchProfile modelName profiles arch ∈ profiles ∧
    isAuthoritativeForArch (normArch arch) (matchProfile modelName profiles arch) = true := by
  obtain ⟨q, hq, hqPred, hqMem⟩ :=
    findFirstProfile_some_of_mem (isAuthoritativeForArch (normArch arch)) profiles authP hAuthMem hAuth
  have hBlockedNone :
      (if (normArch arch).isEmpty then none
       else findFirstProfile (isBlockedForArch (normArch arch)) profiles) = none := by
    split
    · rfl
    · cases hf : findFirstProfile (isBlockedForArch (normArch arch)) profiles with
      | none => rfl
      | some r =>
        have ⟨hm, hp⟩ := findFirstProfile_mem _ profiles r hf
        rw [hNoBlockedArch r hm] at hp; cases hp
  unfold matchProfile matchProfileCore
  rw [hBlockedNone]
  simp only [hBest, hBestNotBlocked, hBestNoMarkers, hBestNoArch, hArch, hq,
    Bool.not_true, Bool.not_false, Bool.false_and, Bool.true_and,
    Bool.false_eq_true, ↓reduceIte]
  exact ⟨hqMem, hqPred⟩

/-- Theorem 8: Longest filename-pattern optimality of `passOne`. -/
theorem match_profile_longest_pattern (modelName : String) (profiles : List ProfileSpec)
    (best : ProfileSpec) (bestLen : Nat)
    (hBest : (passOne modelName.toLower profiles none none).1 = some (best, bestLen)) :
    ∀ p ∈ profiles, ∀ pat ∈ p.patterns, patMatches modelName.toLower pat = true →
      pat.length ≤ bestLen :=
  (passOne_ge_best modelName.toLower profiles none none best bestLen hBest).2

end AutoTunerFormal.ProfilePrecedence
