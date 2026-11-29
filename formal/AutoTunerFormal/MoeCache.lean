import AutoTunerFormal.Basic

/-!
# AutoTunerFormal.MoeCache

Formal specification and verification of Auto-Tuner's MoE cache planner
(`tuner.py:plan_moe_cache`) and 4-tier storage/memory pool accounting
(GPU VRAM → System RAM → NVMe/SSD → Archive/HDD):

- Device GPU cache: `--moe-cache-mib N` (mainline b11538+, PR #29680 / #30966)
- Host RAM cache backed by GGUF file reads: `--moe-cache-host-mib N` (Draft PR #33248)
- CPU miss-compute share: `--moe-cache-cpu-share F` (mainline b12191+, PR #30966)

Proved properties (11 theorems, zero `sorry`, standard axioms only):
1. `moeCache_host_requires_device` — `hostMib > 0 → deviceMib > 0` (upstream `arg.cpp` invariant).
2. `moeCache_no_unsupported_device_flag` — unsupported device cache disables all MoE cache flags.
3. `moeCache_no_unsupported_host_flag` — unsupported host cache guarantees `hostMib = 0`.
4. `moeCache_non_moe_disabled` — dense models never enable any MoE cache flag.
5. `moeCache_cpu_only_disabled` — CPU-only launches (`hasGpu = false`) never enable MoE cache.
6. `moeCache_host_requires_opt_in` — without explicit opt-in, `hostMib = 0`.
7. `moeCache_auto_host_requires_capacity_ssd_and_ram_spill` — auto host cache only activates
   in Capacity mode on verified NVMe/SSD storage when CPU experts exceed free RAM.
8. `moeCache_auto_respects_vram_ram_budgets` — auto sizing never exceeds available VRAM,
   RAM, or (on unified memory) the single shared pool.
9. `moeCache_auto_no_overalloc_beyond_experts` — auto sizing never allocates more cache
   than the model's total routed experts.
10. `moeCache_cpu_share_bounded` — `cpuShareBps ≤ 10000`, and 0 whenever device cache or
    `--moe-cache-cpu-share` support is absent.
11. `moeCache_mass_conservation` — GPU weights + CPU weights + disk-backed experts
    conserve exact model weight mass with zero double-counting across pools.
-/

namespace AutoTunerFormal.MoeCache

/-- Align a MiB allocation downward to a 256 MiB boundary. -/
def alignDown256 (x : Nat) : Nat :=
  (x / 256) * 256

/-- Minimum useful cache allocation in MiB when auto-sizing. -/
def minUsefulCacheMib : Nat := 512

/-- Input parameters to `planMoeCache` (all sizes in exact MiB; share in basis points 0..10000). -/
structure MoeCacheInput where
  isMoe : Bool
  hasGpu : Bool
  unifiedMemory : Bool
  totalExpertMib : Nat
  cpuExpertMib : Nat
  freeVramForCacheMib : Nat
  freeRamForCacheMib : Nat
  supportsDeviceCache : Bool
  supportsHostCache : Bool
  supportsCpuShare : Bool
  storageIsFastSsd : Bool
  isCapacityMode : Bool
  enableHostOptIn : Bool
  autoSize : Bool
  requestedDeviceMib : Nat
  requestedHostMib : Nat
  requestedCpuShareBps : Nat
  deriving Repr, DecidableEq

/-- Output of `planMoeCache`. -/
structure MoeCachePlan where
  deviceMib : Nat
  hostMib : Nat
  cpuShareBps : Nat
  diskBackedExpertsMib : Nat
  deriving Repr, DecidableEq

/-- Weight placement breakdown across the 3 active weight tiers (VRAM / RAM / Disk). -/
structure WeightPoolBreakdown where
  gpuWeightsMib : Nat
  cpuWeightsMib : Nat
  diskBackedMib : Nat
  deriving Repr, DecidableEq

/-- Whether disk-backed host cache is wanted (auto Capacity+SSD+spill or explicit manual). -/
def wantsHostCache (inp : MoeCacheInput) : Bool :=
  let hostAllowed := inp.enableHostOptIn && inp.supportsHostCache
  let autoWantsHost :=
    hostAllowed &&
    inp.autoSize &&
    decide (inp.requestedHostMib = 0) &&
    inp.isCapacityMode &&
    inp.storageIsFastSsd &&
    decide (inp.cpuExpertMib > inp.freeRamForCacheMib) &&
    decide (inp.totalExpertMib > 0)
  let manualWantsHost := hostAllowed && decide (inp.requestedHostMib > 0)
  autoWantsHost || manualWantsHost

/-- Device GPU MoE cache allocation in MiB. -/
def computeDeviceMib (inp : MoeCacheInput) (wantsHost : Bool) : Nat :=
  if inp.requestedDeviceMib > 0 then
    if inp.autoSize then
      min inp.requestedDeviceMib (min inp.freeVramForCacheMib inp.totalExpertMib)
    else
      inp.requestedDeviceMib
  else if inp.autoSize && (decide (inp.cpuExpertMib > 0) || wantsHost) then
    let capVram :=
      if inp.isCapacityMode then
        inp.freeVramForCacheMib * 50 / 100
      else
        inp.freeVramForCacheMib * 60 / 100
    let expertBound := if wantsHost then inp.totalExpertMib else inp.cpuExpertMib
    let raw := alignDown256 (min capVram expertBound)
    if raw ≥ minUsefulCacheMib then raw else 0
  else
    0

/-- Host RAM MoE cache allocation in MiB (always 0 when `deviceMib = 0`). -/
def computeHostMib (inp : MoeCacheInput) (wantsHost : Bool) (deviceMib : Nat) : Nat :=
  if deviceMib = 0 || !wantsHost then
    0
  else
    let hostBudget :=
      if inp.unifiedMemory then
        inp.freeRamForCacheMib - deviceMib
      else
        inp.freeRamForCacheMib
    if inp.requestedHostMib > 0 then
      if inp.autoSize then
        min inp.requestedHostMib (min hostBudget inp.totalExpertMib)
      else
        inp.requestedHostMib
    else
      let raw := alignDown256 (min (hostBudget * 75 / 100) inp.totalExpertMib)
      if raw ≥ minUsefulCacheMib then raw else 0

/-- CPU miss-compute share in basis points (`0..10000`, representing `0.00..1.00`). -/
def computeCpuShareBps (inp : MoeCacheInput) (deviceMib hostMib : Nat) : Nat :=
  if deviceMib = 0 || !inp.supportsCpuShare then
    0
  else if hostMib > 0 && inp.autoSize then
    0
  else
    min 10000 inp.requestedCpuShareBps

/-- Exact specification of `tuner.py:plan_moe_cache`. -/
def planMoeCache (inp : MoeCacheInput) : MoeCachePlan :=
  if !inp.isMoe || !inp.hasGpu || !inp.supportsDeviceCache then
    { deviceMib := 0, hostMib := 0, cpuShareBps := 0, diskBackedExpertsMib := 0 }
  else
    let wantsHost := wantsHostCache inp
    let deviceMib := computeDeviceMib inp wantsHost
    let hostMib := computeHostMib inp wantsHost deviceMib
    let cpuShareBps := computeCpuShareBps inp deviceMib hostMib
    let diskBacked := if hostMib > 0 then inp.totalExpertMib else 0
    { deviceMib, hostMib, cpuShareBps, diskBackedExpertsMib := diskBacked }

/-- Exact weight-pool breakdown preventing double-counting between RAM and Disk.
    When `plan.hostMib > 0` (PR #33248), all routed experts become file-backed on disk
    (`diskBackedMib = gpuExpertMib + cpuExpertMib`), while GPU holds shared weights and
    CPU holds only non-expert host weights (`fixedCpuMib`). -/
def moeWeightPools (sharedGpuMib fixedCpuMib gpuExpertMib cpuExpertMib : Nat)
    (plan : MoeCachePlan) : WeightPoolBreakdown :=
  if plan.hostMib > 0 then
    { gpuWeightsMib := sharedGpuMib
      cpuWeightsMib := fixedCpuMib
      diskBackedMib := gpuExpertMib + cpuExpertMib }
  else
    { gpuWeightsMib := sharedGpuMib + gpuExpertMib
      cpuWeightsMib := fixedCpuMib + cpuExpertMib
      diskBackedMib := 0 }

/-! ## Helper Lemmas -/

private theorem alignDown256_le (x : Nat) : alignDown256 x ≤ x := by
  unfold alignDown256
  omega

private theorem pct_le_self (x p : Nat) (hp : p ≤ 100) : x * p / 100 ≤ x := by
  have h1 : x * p ≤ x * 100 := Nat.mul_le_mul_left x hp
  omega

private theorem computeHostMib_zero_of_dev_zero (inp : MoeCacheInput) (w : Bool) :
    computeHostMib inp w 0 = 0 := by
  simp [computeHostMib]

private theorem computeHostMib_zero_of_not_wants (inp : MoeCacheInput) (d : Nat) :
    computeHostMib inp false d = 0 := by
  simp [computeHostMib]

private theorem computeDeviceMib_le_vram (inp : MoeCacheInput) (w : Bool)
    (hReqDev : inp.requestedDeviceMib = 0) :
    computeDeviceMib inp w ≤ inp.freeVramForCacheMib := by
  unfold computeDeviceMib
  simp only [hReqDev, Nat.lt_irrefl, ↓reduceIte]
  by_cases hcond : (inp.autoSize && (decide (inp.cpuExpertMib > 0) || w)) = true
  · simp only [hcond, ↓reduceIte]
    have hCap : (if inp.isCapacityMode then inp.freeVramForCacheMib * 50 / 100
                 else inp.freeVramForCacheMib * 60 / 100) ≤ inp.freeVramForCacheMib := by
      cases inp.isCapacityMode
      · exact pct_le_self _ 60 (by decide)
      · exact pct_le_self _ 50 (by decide)
    by_cases hmin : alignDown256
        (min (if inp.isCapacityMode = true then inp.freeVramForCacheMib * 50 / 100
              else inp.freeVramForCacheMib * 60 / 100)
          (if w = true then inp.totalExpertMib else inp.cpuExpertMib)) ≥ minUsefulCacheMib
    · simp only [hmin, ↓reduceIte]
      exact Nat.le_trans (alignDown256_le _) (Nat.le_trans (Nat.min_le_left _ _) hCap)
    · simp only [hmin, ↓reduceIte]
      exact Nat.zero_le _
  · simp only [hcond, Bool.false_eq_true, ↓reduceIte]
    exact Nat.zero_le _

private theorem computeDeviceMib_le_experts (inp : MoeCacheInput) (w : Bool)
    (hAuto : inp.autoSize = true) (hCpuLe : inp.cpuExpertMib ≤ inp.totalExpertMib) :
    computeDeviceMib inp w ≤ inp.totalExpertMib := by
  unfold computeDeviceMib
  by_cases hreq : inp.requestedDeviceMib > 0
  · simp only [hreq, hAuto, ↓reduceIte]
    exact Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_right _ _)
  · simp only [hreq, ↓reduceIte]
    by_cases hcond : (inp.autoSize && (decide (inp.cpuExpertMib > 0) || w)) = true
    · simp only [hcond, ↓reduceIte]
      have hBound : (if w = true then inp.totalExpertMib else inp.cpuExpertMib) ≤ inp.totalExpertMib := by
        cases w
        · exact hCpuLe
        · exact Nat.le_refl _
      by_cases hmin : alignDown256
          (min (if inp.isCapacityMode = true then inp.freeVramForCacheMib * 50 / 100
                else inp.freeVramForCacheMib * 60 / 100)
            (if w = true then inp.totalExpertMib else inp.cpuExpertMib)) ≥ minUsefulCacheMib
      · simp only [hmin, ↓reduceIte]
        exact Nat.le_trans (alignDown256_le _) (Nat.le_trans (Nat.min_le_right _ _) hBound)
      · simp only [hmin, ↓reduceIte]
        exact Nat.zero_le _
    · simp only [hcond, Bool.false_eq_true, ↓reduceIte]
      exact Nat.zero_le _

private theorem computeHostMib_le_budget (inp : MoeCacheInput) (w : Bool) (d : Nat)
    (hReqHost : inp.requestedHostMib = 0) :
    computeHostMib inp w d ≤
      (if inp.unifiedMemory then inp.freeRamForCacheMib - d else inp.freeRamForCacheMib) := by
  unfold computeHostMib
  by_cases hskip : (decide (d = 0) || !w) = true
  · simp only [hskip, ↓reduceIte]
    exact Nat.zero_le _
  · simp only [hskip, Bool.false_eq_true, ↓reduceIte, hReqHost, Nat.lt_irrefl]
    let b := if inp.unifiedMemory = true then inp.freeRamForCacheMib - d else inp.freeRamForCacheMib
    change (if alignDown256 (min (b * 75 / 100) inp.totalExpertMib) ≥ minUsefulCacheMib
            then alignDown256 (min (b * 75 / 100) inp.totalExpertMib) else 0) ≤ b
    by_cases hmin : alignDown256 (min (b * 75 / 100) inp.totalExpertMib) ≥ minUsefulCacheMib
    · simp only [hmin, ↓reduceIte]
      exact Nat.le_trans (alignDown256_le _)
        (Nat.le_trans (Nat.min_le_left _ _) (pct_le_self b 75 (by decide)))
    · simp only [hmin, ↓reduceIte]
      exact Nat.zero_le _

private theorem computeHostMib_le_experts (inp : MoeCacheInput) (w : Bool) (d : Nat)
    (hAuto : inp.autoSize = true) :
    computeHostMib inp w d ≤ inp.totalExpertMib := by
  unfold computeHostMib
  by_cases hskip : (decide (d = 0) || !w) = true
  · simp only [hskip, ↓reduceIte]
    exact Nat.zero_le _
  · simp only [hskip, Bool.false_eq_true, ↓reduceIte]
    let b := if inp.unifiedMemory = true then inp.freeRamForCacheMib - d else inp.freeRamForCacheMib
    change (if inp.requestedHostMib > 0 then
              if inp.autoSize = true then min inp.requestedHostMib (min b inp.totalExpertMib)
              else inp.requestedHostMib
            else
              if alignDown256 (min (b * 75 / 100) inp.totalExpertMib) ≥ minUsefulCacheMib
              then alignDown256 (min (b * 75 / 100) inp.totalExpertMib) else 0) ≤ inp.totalExpertMib
    by_cases hreq : inp.requestedHostMib > 0
    · simp only [hreq, hAuto, ↓reduceIte]
      exact Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_right _ _)
    · simp only [hreq, ↓reduceIte]
      by_cases hmin : alignDown256 (min (b * 75 / 100) inp.totalExpertMib) ≥ minUsefulCacheMib
      · simp only [hmin, ↓reduceIte]
        exact Nat.le_trans (alignDown256_le _) (Nat.min_le_right _ _)
      · simp only [hmin, ↓reduceIte]
        exact Nat.zero_le _

/-! ## Main Public Theorems -/

/-- Theorem 1: `--moe-cache-host-mib > 0` ALWAYS implies `--moe-cache-mib > 0`
    (prevents upstream PR #33248 `common/arg.cpp` startup exception). -/
theorem moeCache_host_requires_device (inp : MoeCacheInput)
    (hHost : (planMoeCache inp).hostMib > 0) :
    (planMoeCache inp).deviceMib > 0 := by
  unfold planMoeCache at hHost ⊢
  by_cases hOff : (!inp.isMoe || !inp.hasGpu || !inp.supportsDeviceCache) = true
  · simp [hOff] at hHost
  · simp only [hOff, Bool.false_eq_true, ↓reduceIte] at hHost ⊢
    by_cases hd : computeDeviceMib inp (wantsHostCache inp) = 0
    · rw [hd, computeHostMib_zero_of_dev_zero] at hHost
      omega
    · omega

/-- Theorem 2: Without `--moe-cache-mib` binary support, no MoE cache is ever planned. -/
theorem moeCache_no_unsupported_device_flag (inp : MoeCacheInput)
    (hNoDev : inp.supportsDeviceCache = false) :
    (planMoeCache inp).deviceMib = 0 ∧
    (planMoeCache inp).hostMib = 0 ∧
    (planMoeCache inp).cpuShareBps = 0 := by
  simp [planMoeCache, hNoDev]

/-- Theorem 3: Without `--moe-cache-host-mib` binary support, `hostMib` is ALWAYS 0. -/
theorem moeCache_no_unsupported_host_flag (inp : MoeCacheInput)
    (hNoHost : inp.supportsHostCache = false) :
    (planMoeCache inp).hostMib = 0 ∧ (planMoeCache inp).diskBackedExpertsMib = 0 := by
  have hw : wantsHostCache inp = false := by simp [wantsHostCache, hNoHost]
  unfold planMoeCache
  split
  · simp
  · simp [hw, computeHostMib_zero_of_not_wants]

/-- Theorem 4: Non-MoE (dense) models never activate any MoE cache setting. -/
theorem moeCache_non_moe_disabled (inp : MoeCacheInput) (hDense : inp.isMoe = false) :
    (planMoeCache inp).deviceMib = 0 ∧
    (planMoeCache inp).hostMib = 0 ∧
    (planMoeCache inp).cpuShareBps = 0 := by
  simp [planMoeCache, hDense]

/-- Theorem 5: CPU-only launches (`hasGpu = false`) never activate any MoE cache setting. -/
theorem moeCache_cpu_only_disabled (inp : MoeCacheInput) (hCpu : inp.hasGpu = false) :
    (planMoeCache inp).deviceMib = 0 ∧
    (planMoeCache inp).hostMib = 0 ∧
    (planMoeCache inp).cpuShareBps = 0 := by
  simp [planMoeCache, hCpu]

/-- Theorem 6: Disk-backed host cache strictly requires explicit experimental opt-in. -/
theorem moeCache_host_requires_opt_in (inp : MoeCacheInput)
    (hNoOpt : inp.enableHostOptIn = false) :
    (planMoeCache inp).hostMib = 0 ∧ (planMoeCache inp).diskBackedExpertsMib = 0 := by
  have hw : wantsHostCache inp = false := by simp [wantsHostCache, hNoOpt]
  unfold planMoeCache
  split
  · simp
  · simp [hw, computeHostMib_zero_of_not_wants]

/-- Theorem 7: Automatic host cache sizing (`requestedHostMib = 0`) ONLY activates in
    Capacity mode, on fast NVMe/SSD storage, when CPU experts exceed free RAM. -/
theorem moeCache_auto_host_requires_capacity_ssd_and_ram_spill (inp : MoeCacheInput)
    (hAutoReq : inp.requestedHostMib = 0)
    (hHost : (planMoeCache inp).hostMib > 0) :
    inp.isCapacityMode = true ∧
    inp.storageIsFastSsd = true ∧
    inp.cpuExpertMib > inp.freeRamForCacheMib := by
  unfold planMoeCache at hHost
  split at hHost
  · simp at hHost
  · dsimp only at hHost
    have hw : wantsHostCache inp = true := by
      cases hwc : wantsHostCache inp with
      | true => rfl
      | false =>
        rw [hwc, computeHostMib_zero_of_not_wants] at hHost
        omega
    unfold wantsHostCache at hw
    simp only [hAutoReq, Nat.lt_irrefl, decide_false, Bool.and_false, Bool.or_false,
      decide_true, Bool.and_true, Bool.and_eq_true, decide_eq_true_eq] at hw
    exact ⟨hw.1.1.1.2, hw.1.1.2, hw.1.2⟩

/-- Theorem 8: Auto sizing (`requestedDeviceMib = 0 ∧ requestedHostMib = 0`) ALWAYS
    respects VRAM, RAM, and (on unified memory) the combined single-pool budget. -/
theorem moeCache_auto_respects_vram_ram_budgets (inp : MoeCacheInput)
    (hReqDev : inp.requestedDeviceMib = 0)
    (hReqHost : inp.requestedHostMib = 0) :
    (planMoeCache inp).deviceMib ≤ inp.freeVramForCacheMib ∧
    (planMoeCache inp).hostMib ≤ inp.freeRamForCacheMib ∧
    (inp.unifiedMemory = true →
      (planMoeCache inp).deviceMib + (planMoeCache inp).hostMib ≤
        max (planMoeCache inp).deviceMib inp.freeRamForCacheMib) := by
  unfold planMoeCache
  split
  · simp
  · dsimp only
    have hDev := computeDeviceMib_le_vram inp (wantsHostCache inp) hReqDev
    have hHost := computeHostMib_le_budget inp (wantsHostCache inp)
      (computeDeviceMib inp (wantsHostCache inp)) hReqHost
    refine ⟨hDev, ?_, ?_⟩
    · cases hUni : inp.unifiedMemory
      · simp only [hUni, Bool.false_eq_true, ↓reduceIte] at hHost
        exact hHost
      · simp only [hUni, ↓reduceIte] at hHost
        omega
    · intro hUni
      simp only [hUni, ↓reduceIte] at hHost
      omega

/-- Theorem 9: In auto mode (`autoSize = true`), neither `deviceMib` nor `hostMib`
    ever exceeds `totalExpertMib` (when `cpuExpertMib ≤ totalExpertMib`). -/
theorem moeCache_auto_no_overalloc_beyond_experts (inp : MoeCacheInput)
    (hAuto : inp.autoSize = true)
    (hCpuLe : inp.cpuExpertMib ≤ inp.totalExpertMib) :
    (planMoeCache inp).deviceMib ≤ inp.totalExpertMib ∧
    (planMoeCache inp).hostMib ≤ inp.totalExpertMib := by
  unfold planMoeCache
  split
  · simp
  · dsimp only
    exact ⟨computeDeviceMib_le_experts inp (wantsHostCache inp) hAuto hCpuLe,
           computeHostMib_le_experts inp (wantsHostCache inp) _ hAuto⟩

/-- Theorem 10: `cpuShareBps` is always in `[0, 10000]` and is 0 whenever device cache
    is inactive or `--moe-cache-cpu-share` is unsupported by the binary. -/
theorem moeCache_cpu_share_bounded (inp : MoeCacheInput) :
    (planMoeCache inp).cpuShareBps ≤ 10000 ∧
    (((planMoeCache inp).deviceMib = 0 ∨ inp.supportsCpuShare = false) →
      (planMoeCache inp).cpuShareBps = 0) := by
  unfold planMoeCache
  split
  · simp
  · dsimp only
    constructor
    · unfold computeCpuShareBps
      split
      · exact Nat.zero_le _
      · split
        · exact Nat.zero_le _
        · exact Nat.min_le_left _ _
    · intro hOff
      unfold computeCpuShareBps
      rcases hOff with hDev0 | hNoShare
      · simp [hDev0]
      · simp [hNoShare]

/-- Theorem 11: Exact weight conservation across VRAM, RAM, and Disk — routed experts
    are NEVER double-counted in both RAM and Disk. -/
theorem moeCache_mass_conservation
    (sharedGpuMib fixedCpuMib gpuExpertMib cpuExpertMib modelMib : Nat)
    (plan : MoeCachePlan)
    (hTotal : sharedGpuMib + fixedCpuMib + gpuExpertMib + cpuExpertMib = modelMib) :
    let pools := moeWeightPools sharedGpuMib fixedCpuMib gpuExpertMib cpuExpertMib plan
    pools.gpuWeightsMib + pools.cpuWeightsMib + pools.diskBackedMib = modelMib := by
  unfold moeWeightPools
  split <;> dsimp only <;> omega

end AutoTunerFormal.MoeCache
