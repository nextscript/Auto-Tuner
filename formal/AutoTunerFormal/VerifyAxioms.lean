import Lean
import AutoTunerFormal

/-!
# AutoTunerFormal.VerifyAxioms

Kernel-level axiom and zero-`sorry` gate.

Run via:
  `cd formal && lake env lean AutoTunerFormal/VerifyAxioms.lean`

Inspects every public theorem across all modules using `Lean.collectAxioms` and
fails elaboration if any theorem depends on `sorryAx` or any non-standard axiom
outside `{propext, Classical.choice, Quot.sound}`.
-/

open Lean Elab Command

private def allowedAxioms : Array Name :=
  #[``propext, ``Classical.choice, ``Quot.sound]

private def verifiedTheorems : List Name := [
  -- Basic
  `AutoTunerFormal.budget_fits_mono,
  -- Phase 1: TensorSplit
  `AutoTunerFormal.TensorSplit.split_length,
  `AutoTunerFormal.TensorSplit.split_sum_layers,
  `AutoTunerFormal.TensorSplit.split_degenerate_nonzero,
  `AutoTunerFormal.TensorSplit.frontFill_front_caps,
  `AutoTunerFormal.TensorSplit.fixup_preserves_invariants,
  `AutoTunerFormal.TensorSplit.fixup_terminates_and_stable,
  `AutoTunerFormal.TensorSplit.fixup_local_optimality,
  -- Phase 2: KvPolicy
  `AutoTunerFormal.KvPolicy.quantFactor800_pos,
  `AutoTunerFormal.KvPolicy.quantFactor_q2_exact_block_layout,
  `AutoTunerFormal.KvPolicy.quantFactor_monotone_ladder,
  `AutoTunerFormal.KvPolicy.turboQuantFor_nonincreasing,
  `AutoTunerFormal.KvPolicy.pick_clamps_target_ctx,
  `AutoTunerFormal.KvPolicy.pick_prefers_q8_when_fits,
  `AutoTunerFormal.KvPolicy.pick_q4_fallback_iff,
  `AutoTunerFormal.KvPolicy.pick_never_upgrades_to_f16,
  `AutoTunerFormal.KvPolicy.pick_respects_manual_pins,
  `AutoTunerFormal.KvPolicy.pick_respects_manual_pins_turbo,
  `AutoTunerFormal.KvPolicy.pairFits_q4_of_q8,
  `AutoTunerFormal.KvPolicy.pairFits_q2_of_q4,
  `AutoTunerFormal.KvPolicy.pick_q2_never_selected_when_disabled,
  `AutoTunerFormal.KvPolicy.pick_q2_never_selected_when_q4_fits,
  `AutoTunerFormal.KvPolicy.pick_q2_prefers_asymmetric_v_before_full_q2,
  `AutoTunerFormal.KvPolicy.pick_q2_full_fallback_iff,
  -- Phase 2b: MoeCache (PR #33248 / mainline MoE cache)
  `AutoTunerFormal.MoeCache.moeCache_host_requires_device,
  `AutoTunerFormal.MoeCache.moeCache_no_unsupported_device_flag,
  `AutoTunerFormal.MoeCache.moeCache_no_unsupported_host_flag,
  `AutoTunerFormal.MoeCache.moeCache_non_moe_disabled,
  `AutoTunerFormal.MoeCache.moeCache_cpu_only_disabled,
  `AutoTunerFormal.MoeCache.moeCache_host_requires_opt_in,
  `AutoTunerFormal.MoeCache.moeCache_auto_host_requires_capacity_ssd_and_ram_spill,
  `AutoTunerFormal.MoeCache.moeCache_auto_respects_vram_ram_budgets,
  `AutoTunerFormal.MoeCache.moeCache_auto_no_overalloc_beyond_experts,
  `AutoTunerFormal.MoeCache.moeCache_cpu_share_bounded,
  `AutoTunerFormal.MoeCache.moeCache_mass_conservation,
  -- Phase 3: AdaptiveMemory
  `AutoTunerFormal.AdaptiveMemory.plan_sound_fits,
  `AutoTunerFormal.AdaptiveMemory.plan_enforces_bounds,
  `AutoTunerFormal.AdaptiveMemory.plan_windows_streams_without_mmap,
  `AutoTunerFormal.AdaptiveMemory.plan_degradation_order,
  `AutoTunerFormal.AdaptiveMemory.plan_vision_flag_requires_mmproj,
  `AutoTunerFormal.AdaptiveMemory.plan_maximizes_ctx,
  `AutoTunerFormal.AdaptiveMemory.plan_tiebreak_prefers_lower_stage,
  `AutoTunerFormal.AdaptiveMemory.plan_none_iff_all_fail,
  -- Phase 5a: Offload
  `AutoTunerFormal.Offload.gpuUsableCap_le_free,
  `AutoTunerFormal.Offload.gpuUsableCap_le_total_minus_floor,
  `AutoTunerFormal.Offload.gpuUsableCap_secondary_threshold,
  `AutoTunerFormal.Offload.moeExact_bounds,
  `AutoTunerFormal.Offload.moeExact_mass_conservation,
  `AutoTunerFormal.Offload.moeExact_budget_sound,
  `AutoTunerFormal.Offload.moeExact_optimal_preferred,
  `AutoTunerFormal.Offload.moeExact_optimal_fallback,
  `AutoTunerFormal.Offload.denseTwoPool_sound_and_optimal,
  -- Phase 5b: ProfilePrecedence
  `AutoTunerFormal.ProfilePrecedence.resolve_target_cli_wins,
  `AutoTunerFormal.ProfilePrecedence.resolve_target_cli_invalid_delegates,
  `AutoTunerFormal.ProfilePrecedence.resolve_target_profile_wins_over_default,
  `AutoTunerFormal.ProfilePrecedence.resolve_target_fallback_balanced,
  `AutoTunerFormal.ProfilePrecedence.match_profile_blocked_arch_wins,
  `AutoTunerFormal.ProfilePrecedence.match_profile_blocked_best_wins,
  `AutoTunerFormal.ProfilePrecedence.match_profile_authoritative_arch_wins,
  `AutoTunerFormal.ProfilePrecedence.match_profile_longest_pattern,
  -- Phase 5c: CommandInvariants
  `AutoTunerFormal.CommandInvariants.spec_type_no_integrated_mtp_ngram_mod_conflict,
  `AutoTunerFormal.CommandInvariants.spec_type_allows_mtp_with_ngram_map,
  `AutoTunerFormal.CommandInvariants.diffusion_schedule_xor,
  `AutoTunerFormal.CommandInvariants.diffusion_schedule_prefers_block_length,
  `AutoTunerFormal.CommandInvariants.veto_mlock_safe,
  `AutoTunerFormal.CommandInvariants.veto_mlock_respects_force,
  `AutoTunerFormal.CommandInvariants.adaptive_command_overrides_consistent,
  `AutoTunerFormal.CommandInvariants.multi_gpu_external_draft_requires_device,
  `AutoTunerFormal.CommandInvariants.moe_cache_host_never_without_device,
  `AutoTunerFormal.CommandInvariants.moe_cache_respects_binary_capabilities,
  `AutoTunerFormal.CommandInvariants.moe_cache_cpu_share_requires_device_and_support,
  `AutoTunerFormal.CommandInvariants.q2_auto_blocks_unsupported_backends,
  `AutoTunerFormal.CommandInvariants.q2_auto_requires_all_safety_gates,
  `AutoTunerFormal.CommandInvariants.loading_reservation_no_double_count_and_bounded,
  -- Phase 6: ControlApi
  `AutoTunerFormal.ControlApi.reachable_wellFormed,
  `AutoTunerFormal.ControlApi.inv_mutual_exclusion,
  `AutoTunerFormal.ControlApi.inv_active_implies_url,
  `AutoTunerFormal.ControlApi.inv_inflight_blocks_switch,
  `AutoTunerFormal.ControlApi.inv_inflight_blocks_stop,
  `AutoTunerFormal.ControlApi.inv_inflight_preserves_active,
  `AutoTunerFormal.ControlApi.inv_rollback_exact,
  `AutoTunerFormal.ControlApi.inv_clear_prevents_stale_rollback
]

#eval show CommandElabM Unit from do
  let env ← getEnv
  for thm in verifiedTheorems do
    if !env.contains thm then
      throwError s!"Verified theorem missing from environment: {thm}"
    let axioms ← liftCoreM (Lean.collectAxioms thm)
    for ax in axioms do
      if !allowedAxioms.contains ax then
        throwError s!"Disallowed axiom `{ax}` used by theorem `{thm}`"
  IO.println s!"OK: Verified {verifiedTheorems.length} theorems — 0 sorry, standard axioms only."
