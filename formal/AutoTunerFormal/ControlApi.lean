import AutoTunerFormal.Basic

/-!
# AutoTunerFormal.ControlApi

Formal state-machine model and inductive safety verification of
`control_api.py:ControlApiServer` (lines 479–730):
- `_ensure_model_locked` (split into `startSwitch`, `finishSwitchOk`, `finishSwitchFail`)
- `clear_active` (including concurrent call during an in-flight switch callback)
- `acquire_proxy_lease` / `_release_proxy_lease`
- `stop_active`

Proved invariants over all `Reachable` states:
1. `inv_mutual_exclusion` — never simultaneously active and loading.
2. `inv_active_implies_url` — `activeModel.isSome ↔ backendUrl.isSome`.
3. `inv_inflight_blocks_switch_and_stop` — `inflight > 0` rejects switches and stops with `modelBusy`.
4. `inv_inflight_preserves_active` — while `inflight > 0`, no normal operation alters the active model/URL.
5. `inv_rollback_exact` — `startSwitch` followed immediately by `finishSwitchFail (untouched := true)`
   restores the exact prior state.
6. `inv_clear_prevents_stale_rollback` — `clearActive` during an in-flight switch prevents
   `finishSwitchFail (untouched := true)` from restoring the stale previous model.
-/

namespace AutoTunerFormal.ControlApi

/-- Snapshot of a previously active serving model held locally during `_ensure_model_locked`. -/
structure ActiveSnapshot where
  modelId : String
  runtimeId : String
  backendUrl : String
  deriving Repr, DecidableEq, BEq

/-- Complete abstract state of `ControlApiServer`. -/
structure ApiState where
  activeModel : Option String
  activeRuntime : Option String
  backendUrl : Option String
  loadingModel : Option String
  inflight : Nat
  /-- Local state of the currently locked `_ensure_model_locked` call (if any):
      `(requestedModelId, previousActiveSnapshot)`. -/
  pendingSwitch : Option (String × Option ActiveSnapshot)
  deriving Repr, DecidableEq, BEq

/-- Initial idle server state. -/
def initialState : ApiState :=
  { activeModel := none
    activeRuntime := none
    backendUrl := none
    loadingModel := none
    inflight := 0
    pendingSwitch := none }

/-- Rejection codes corresponding to `ControlApiError.code`. -/
inductive RejectCode where
  | modelBusy
  | noActiveModel
  | switchInProgress
  | noPendingSwitch
  | invalidBackend
  deriving Repr, DecidableEq, BEq

/-- Result of executing a single state-machine action. -/
inductive StepResult where
  | ok (next : ApiState)
  | rejected (code : RejectCode)
  deriving Repr, DecidableEq, BEq

/-- State-machine actions mirroring `ControlApiServer` methods. -/
inductive Action where
  | startSwitch (modelId : String) (runtimeId : Option String)
  | finishSwitchOk (modelId : String) (backendUrl : String) (resolvedRuntime : String)
  | finishSwitchFail (modelId : String) (backendUntouched : Bool)
  | clearActive (modelId : Option String)
  | acquireLease
  | releaseLease
  | stopActive
  deriving Repr, DecidableEq, BEq

/-- Whether `(modelId, runtimeId)` is already the active serving model (fast-path no-op). -/
def isAlreadyServing (s : ApiState) (modelId : String) (runtimeId : Option String) : Bool :=
  s.activeModel == some modelId &&
  s.backendUrl.isSome &&
  s.loadingModel.isNone &&
  match runtimeId with
  | none => true
  | some r => s.activeRuntime == some r

def shouldClearActive (s : ApiState) (filterModel : Option String) : Bool :=
  match filterModel with
  | none => true
  | some m =>
    match s.activeModel, s.loadingModel with
    | none, none => true
    | a, l => (a == some m) || (l == some m)

/-- Deterministic transition function mirroring `control_api.py` lines 479–730. -/
def step (s : ApiState) (a : Action) : StepResult :=
  match a with
  | .startSwitch modelId runtimeId =>
    if s.pendingSwitch.isSome then
      .rejected .switchInProgress
    else if isAlreadyServing s modelId runtimeId then
      .ok s
    else if s.inflight > 0 then
      .rejected .modelBusy
    else
      let prevSnap : Option ActiveSnapshot :=
        match s.activeModel, s.backendUrl with
        | some m, some u => some { modelId := m, runtimeId := s.activeRuntime.getD "", backendUrl := u }
        | _, _ => none
      .ok {
        activeModel := none
        activeRuntime := none
        backendUrl := none
        loadingModel := some modelId
        inflight := s.inflight
        pendingSwitch := some (modelId, prevSnap)
      }
  | .finishSwitchOk modelId url resolvedRuntime =>
    match s.pendingSwitch with
    | some (pm, _) =>
      if pm = modelId then
        if url.isEmpty then
          .rejected .invalidBackend
        else
          .ok {
            activeModel := some modelId
            activeRuntime := some resolvedRuntime
            backendUrl := some url
            loadingModel := none
            inflight := s.inflight
            pendingSwitch := none
          }
      else
        .rejected .noPendingSwitch
    | none => .rejected .noPendingSwitch
  | .finishSwitchFail modelId untouched =>
    match s.pendingSwitch with
    | some (pm, prevOpt) =>
      if pm = modelId then
        let shouldRestore :=
          untouched &&
          prevOpt.isSome &&
          s.activeModel.isNone &&
          (s.loadingModel == some modelId)
        if shouldRestore then
          match prevOpt with
          | some prev =>
            .ok {
              activeModel := some prev.modelId
              activeRuntime := some prev.runtimeId
              backendUrl := some prev.backendUrl
              loadingModel := none
              inflight := s.inflight
              pendingSwitch := none
            }
          | none =>
            .ok { s with loadingModel := none, pendingSwitch := none }
        else
          .ok { s with loadingModel := none, pendingSwitch := none }
      else
        .rejected .noPendingSwitch
    | none => .rejected .noPendingSwitch
  | .clearActive filterModel =>
    if shouldClearActive s filterModel then
      .ok {
        activeModel := none
        activeRuntime := none
        backendUrl := none
        loadingModel := none
        inflight := s.inflight
        pendingSwitch := s.pendingSwitch
      }
    else
      .ok s
  | .acquireLease =>
    if s.pendingSwitch.isSome then
      .rejected .switchInProgress
    else if s.activeModel.isSome && s.backendUrl.isSome then
      .ok { s with inflight := s.inflight + 1 }
    else
      .rejected .noActiveModel
  | .releaseLease =>
    .ok { s with inflight := s.inflight - 1 }
  | .stopActive =>
    if s.pendingSwitch.isSome then
      .rejected .switchInProgress
    else if s.inflight > 0 then
      .rejected .modelBusy
    else
      .ok {
        activeModel := none
        activeRuntime := none
        backendUrl := none
        loadingModel := none
        inflight := 0
        pendingSwitch := none
      }

/-- Inductive reachability from `initialState` under `step`. -/
inductive Reachable : ApiState → Prop where
  | init : Reachable initialState
  | next {s s' : ApiState} {a : Action} :
      Reachable s → step s a = .ok s' → Reachable s'

/-- Combined inductive invariant maintained by every transition. -/
def WellFormed (s : ApiState) : Prop :=
  ¬(s.activeModel.isSome = true ∧ s.loadingModel.isSome = true) ∧
  (s.activeModel.isSome = true ↔ s.backendUrl.isSome = true)

private theorem wellFormed_init : WellFormed initialState := by
  simp [WellFormed, initialState]

private theorem wellFormed_step {s s' : ApiState} {a : Action}
    (hwf : WellFormed s) (hstep : step s a = .ok s') : WellFormed s' := by
  cases a with
  | startSwitch m r =>
    simp only [step] at hstep
    by_cases hp : s.pendingSwitch.isSome = true
    · simp [hp] at hstep
    · simp only [hp] at hstep
      by_cases hs : isAlreadyServing s m r = true
      · simp only [hs, ↓reduceIte] at hstep
        cases hstep; exact hwf
      · simp only [hs] at hstep
        by_cases hi : s.inflight > 0
        · simp [hi] at hstep
        · simp only [hi, ↓reduceIte] at hstep
          cases hstep
          simp [WellFormed]
  | finishSwitchOk m url rt =>
    simp only [step] at hstep
    cases hp : s.pendingSwitch with
    | none => simp [hp] at hstep
    | some pair =>
      simp only [hp] at hstep
      rcases pair with ⟨pm, prev⟩
      by_cases heq : pm = m
      · simp only [heq, ↓reduceIte] at hstep
        by_cases hu : url.isEmpty = true
        · simp [hu] at hstep
        · simp only [hu] at hstep
          cases hstep
          simp [WellFormed]
      · simp [heq] at hstep
  | finishSwitchFail m untouched =>
    simp only [step] at hstep
    cases hp : s.pendingSwitch with
    | none => simp [hp] at hstep
    | some pair =>
      simp only [hp] at hstep
      rcases pair with ⟨pm, prev⟩
      by_cases heq : pm = m
      · simp only [heq, ↓reduceIte] at hstep
        by_cases hr : (untouched && prev.isSome && s.activeModel.isNone && (s.loadingModel == some m)) = true
        · simp only [hr, ↓reduceIte] at hstep
          cases prev with
          | none =>
            cases hstep
            simp [WellFormed, hwf.2]
          | some snap =>
            cases hstep
            simp [WellFormed]
        · simp only [hr] at hstep
          cases hstep
          simp [WellFormed, hwf.2]
      · simp [heq] at hstep
  | clearActive filterModel =>
    simp only [step] at hstep
    by_cases hc : shouldClearActive s filterModel = true
    · simp only [hc, ↓reduceIte] at hstep
      cases hstep
      simp [WellFormed]
    · simp only [hc] at hstep
      cases hstep
      exact hwf
  | acquireLease =>
    simp only [step] at hstep
    by_cases hp : s.pendingSwitch.isSome = true
    · simp [hp] at hstep
    · simp only [hp] at hstep
      by_cases ha : (s.activeModel.isSome && s.backendUrl.isSome) = true
      · simp only [ha, ↓reduceIte] at hstep
        cases hstep
        exact hwf
      · simp [ha] at hstep
  | releaseLease =>
    simp only [step] at hstep
    cases hstep
    exact hwf
  | stopActive =>
    simp only [step] at hstep
    by_cases hp : s.pendingSwitch.isSome = true
    · simp [hp] at hstep
    · simp only [hp] at hstep
      by_cases hi : s.inflight > 0
      · simp [hi] at hstep
      · simp only [hi, ↓reduceIte] at hstep
        cases hstep
        simp [WellFormed]

theorem reachable_wellFormed {s : ApiState} (hr : Reachable s) : WellFormed s := by
  induction hr with
  | init => exact wellFormed_init
  | next _ hstep ih => exact wellFormed_step ih hstep

/-! ## Main Public Safety Theorems -/

/-- Theorem 1 (Mutual Exclusion): No reachable state is simultaneously active and loading. -/
theorem inv_mutual_exclusion {s : ApiState} (hr : Reachable s) :
    ¬(s.activeModel.isSome = true ∧ s.loadingModel.isSome = true) :=
  (reachable_wellFormed hr).1

/-- Theorem 2 (Active-URL Consistency): `activeModel` is present iff `backendUrl` is present. -/
theorem inv_active_implies_url {s : ApiState} (hr : Reachable s) :
    s.activeModel.isSome = true ↔ s.backendUrl.isSome = true :=
  (reachable_wellFormed hr).2

/-- Theorem 3a (Lease Protection — Switch): When `inflight > 0` and no switch is already
    in progress, switching to a different model or runtime is always rejected with `modelBusy`. -/
theorem inv_inflight_blocks_switch (s : ApiState) (m : String) (r : Option String)
    (hNoPend : s.pendingSwitch = none)
    (hNotServing : isAlreadyServing s m r = false)
    (hInflight : s.inflight > 0) :
    step s (.startSwitch m r) = .rejected .modelBusy := by
  simp [step, hNoPend, hNotServing, hInflight]

/-- Theorem 3b (Lease Protection — Stop): When `inflight > 0` and no switch is in progress,
    `stopActive` is always rejected with `modelBusy`. -/
theorem inv_inflight_blocks_stop (s : ApiState)
    (hNoPend : s.pendingSwitch = none) (hInflight : s.inflight > 0) :
    step s .stopActive = .rejected .modelBusy := by
  simp [step, hNoPend, hInflight]

/-- Normal (non-external-clear) operations cannot disturb an active serving model
    while `inflight > 0` and no switch is pending. -/
def isNormalOp : Action → Bool
  | .clearActive _ => false
  | _              => true

/-- Theorem 4: While `inflight > 0` and idle (`pendingSwitch = none`), every succeeding
    normal operation preserves `activeModel`, `activeRuntime`, and `backendUrl`. -/
theorem inv_inflight_preserves_active (s s' : ApiState) (a : Action)
    (hNormal : isNormalOp a = true)
    (hNoPend : s.pendingSwitch = none)
    (hInflight : s.inflight > 0)
    (hStep : step s a = .ok s') :
    s'.activeModel = s.activeModel ∧
    s'.activeRuntime = s.activeRuntime ∧
    s'.backendUrl = s.backendUrl := by
  cases a with
  | startSwitch m r =>
    simp only [step, hNoPend, Option.isSome_none, Bool.false_eq_true, ↓reduceIte] at hStep
    by_cases hs : isAlreadyServing s m r = true
    · simp only [hs, ↓reduceIte] at hStep
      cases hStep; exact ⟨rfl, rfl, rfl⟩
    · simp [hs, hInflight] at hStep
  | finishSwitchOk m u rt =>
    simp [step, hNoPend] at hStep
  | finishSwitchFail m u =>
    simp [step, hNoPend] at hStep
  | clearActive _ =>
    simp [isNormalOp] at hNormal
  | acquireLease =>
    simp only [step, hNoPend, Option.isSome_none, Bool.false_eq_true, ↓reduceIte] at hStep
    by_cases ha : (s.activeModel.isSome && s.backendUrl.isSome) = true
    · simp only [ha, ↓reduceIte] at hStep
      cases hStep; exact ⟨rfl, rfl, rfl⟩
    · simp [ha] at hStep
  | releaseLease =>
    simp only [step] at hStep
    cases hStep
    exact ⟨rfl, rfl, rfl⟩
  | stopActive =>
    simp [step, hNoPend, hInflight] at hStep

/-- Theorem 5 (Exact Rollback): If an active serving state starts switching to `m` and
    immediately fails with `backendUntouched = true`, the exact prior active model,
    runtime, URL, and idle flags are restored. -/
theorem inv_rollback_exact (s s1 s2 : ApiState) (m : String) (r : Option String)
    (actM actRt actUrl : String)
    (hNoPend : s.pendingSwitch = none)
    (hNoLoad : s.loadingModel = none)
    (hInflight : s.inflight = 0)
    (hAct : s.activeModel = some actM)
    (hRt : s.activeRuntime = some actRt)
    (hUrl : s.backendUrl = some actUrl)
    (hNotServing : isAlreadyServing s m r = false)
    (hStart : step s (.startSwitch m r) = .ok s1)
    (hFail : step s1 (.finishSwitchFail m true) = .ok s2) :
    s2 = s := by
  unfold step at hStart
  simp only [hNoPend, Option.isSome_none, Bool.false_eq_true, ↓reduceIte,
    hNotServing, hInflight, Nat.lt_irrefl, hAct, hUrl, hRt, Option.getD_some] at hStart
  cases hStart
  unfold step at hFail
  simp only [↓reduceIte, Option.isSome_some, Option.isNone_none, beq_self_eq_true,
    Bool.and_self] at hFail
  cases hFail
  cases s
  simp_all

/-- Theorem 6 (No Stale Rollback After Clear): If `clearActive none` runs during an
    in-flight switch, a subsequent `finishSwitchFail (untouched := true)` MUST NOT
    restore the stale previous model (`activeModel = none`, `backendUrl = none`,
    `loadingModel = none`, `pendingSwitch = none`). -/
theorem inv_clear_prevents_stale_rollback (s s1 s2 s3 : ApiState) (m : String)
    (r : Option String)
    (hNoPend : s.pendingSwitch = none)
    (hNotServing : isAlreadyServing s m r = false)
    (hStart : step s (.startSwitch m r) = .ok s1)
    (hClear : step s1 (.clearActive none) = .ok s2)
    (hFail : step s2 (.finishSwitchFail m true) = .ok s3) :
    s3.activeModel = none ∧ s3.backendUrl = none ∧
    s3.loadingModel = none ∧ s3.pendingSwitch = none := by
  unfold step at hStart
  simp only [hNoPend, Option.isSome_none, Bool.false_eq_true, ↓reduceIte, hNotServing] at hStart
  split at hStart
  · cases hStart
  · cases hStart
    simp only [step, shouldClearActive, ↓reduceIte] at hClear
    cases hClear
    have hneq : (none == some m) = false := rfl
    simp only [step, hneq, Bool.and_false, Bool.false_eq_true, ↓reduceIte] at hFail
    cases hFail
    exact ⟨rfl, rfl, rfl, rfl⟩

end AutoTunerFormal.ControlApi
