import Lean.Data.Json
import AutoTunerFormal

/-!
# AutoTunerFormal.Oracle

Line-delimited JSON oracle CLI exposing all formally verified functions in
`AutoTunerFormal` over `stdin` / `stdout` for fast differential property testing
from Python (`test_formal_differential.py`).
-/

open Lean (Json ToJson FromJson toJson fromJson?)
open AutoTunerFormal
open AutoTunerFormal.TensorSplit
open AutoTunerFormal.KvPolicy
open AutoTunerFormal.MoeCache
open AutoTunerFormal.AdaptiveMemory
open AutoTunerFormal.Offload
open AutoTunerFormal.ProfilePrecedence
open AutoTunerFormal.CommandInvariants
open AutoTunerFormal.ControlApi

namespace AutoTunerFormal.Oracle

private def kvQuantToStr : KvQuant → String
  | .f16        => "f16"
  | .f8_e4m3    => "f8_e4m3"
  | .q8_0       => "q8_0"
  | .q5_0       => "q5_0"
  | .q4_0       => "q4_0"
  | .q2_1       => "q2_1"
  | .turbo4     => "turbo4"
  | .turbo3     => "turbo3"
  | .turbo3_tcq => "turbo3_tcq"
  | .turbo2     => "turbo2"
  | .turbo2_tcq => "turbo2_tcq"

private def strToKvQuant (s : String) : Except String KvQuant :=
  match s.toLower with
  | "f16" | "fp16" | "bf16" => .ok .f16
  | "f8_e4m3" | "fp8"       => .ok .f8_e4m3
  | "q8_0" | "q8_1" | "q8"  => .ok .q8_0
  | "q5_0" | "q5_1" | "q5"  => .ok .q5_0
  | "q4_0" | "q4_1" | "q4" | "iq4_nl" => .ok .q4_0
  | "q2_1" | "q2_0m"        => .ok .q2_1
  | "turbo4"                => .ok .turbo4
  | "turbo3" | "tq3_0"      => .ok .turbo3
  | "turbo3_tcq"            => .ok .turbo3_tcq
  | "turbo2"                => .ok .turbo2
  | "turbo2_tcq"            => .ok .turbo2_tcq
  | other                   => .error s!"unknown KvQuant: {other}"

private def strToBackendKind (s : String) : BackendKind :=
  match s.toLower with
  | "cpu"    => .cpu
  | "vulkan" => .vulkan
  | "cuda"   => .cuda
  | "hip" | "rocm" => .hip
  | "metal"  => .metal
  | "sycl"   => .sycl
  | _        => .unknown

private def loadModeToStr : LoadMode → String
  | .auto      => "auto"
  | .none      => "none"
  | .mmap      => "mmap"
  | .mlock     => "mlock"
  | .mmapMlock => "mmap+mlock"
  | .dio       => "dio"

private def strToLoadMode (s : String) : LoadMode :=
  match s.toLower with
  | "none"       => .none
  | "mmap"       => .mmap
  | "mlock"      => .mlock
  | "mmap+mlock" => .mmapMlock
  | "dio"        => .dio
  | _            => .auto

private def perfTargetToStr : PerfTargetName → String
  | .safe       => "safe"
  | .balanced   => "balanced"
  | .throughput => "throughput"
  | .lowVram    => "low_vram"

private def strToNgramMethod (s : String) : Except String NgramMethod :=
  match s.toLower with
  | "ngram-mod"     => .ok .ngramMod
  | "ngram-map-k"   => .ok .ngramMapK
  | "ngram-map-k4v" => .ok .ngramMapK4v
  | "ngram-simple"  => .ok .ngramSimple
  | "ngram-cache"   => .ok .ngramCache
  | other           => .error s!"unknown NgramMethod: {other}"

private def strToExtSpec (s : String) : Except String ExternalSpecType :=
  match s.toLower with
  | "" | "none"     => .ok .none
  | "mtp" | "draft-mtp" => .ok .mtpHead
  | "eagle3"        => .ok .eagle3
  | "dflash"        => .ok .dflash
  | "dspark"        => .ok .dspark
  | other           => .error s!"unknown ExternalSpecType: {other}"

private def getNatField (j : Json) (k : String) (default : Nat := 0) : Except String Nat :=
  match j.getObjVal? k with
  | .error _ => .ok default
  | .ok Json.null => .ok default
  | .ok v => fromJson? v

private def getOptNatField (j : Json) (k : String) : Except String (Option Nat) :=
  match j.getObjVal? k with
  | .error _ => .ok none
  | .ok Json.null => .ok none
  | .ok v => do
    let n : Nat ← fromJson? v
    pure (some n)

private def getBoolField (j : Json) (k : String) (default : Bool := false) : Except String Bool :=
  match j.getObjVal? k with
  | .error _ => .ok default
  | .ok Json.null => .ok default
  | .ok v => fromJson? v

private def getStrField (j : Json) (k : String) (default : String := "") : Except String String :=
  match j.getObjVal? k with
  | .error _ => .ok default
  | .ok Json.null => .ok default
  | .ok v => fromJson? v

private def getOptStrField (j : Json) (k : String) : Except String (Option String) :=
  match j.getObjVal? k with
  | .error _ => .ok none
  | .ok Json.null => .ok none
  | .ok v => do
    let s : String ← fromJson? v
    pure (some s)

private def getStrListField (j : Json) (k : String) : Except String (List String) :=
  match j.getObjVal? k with
  | .error _ => .ok []
  | .ok Json.null => .ok []
  | .ok v => fromJson? v

private def getOptKvField (j : Json) (k : String) : Except String (Option KvQuant) :=
  match j.getObjVal? k with
  | .error _ => .ok none
  | .ok Json.null => .ok none
  | .ok v => do
    let s : String ← fromJson? v
    let q ← strToKvQuant s
    pure (some q)

private def parseCandidateCfg (j : Json) : Except String CandidateCfg := do
  let lmStr ← getStrField j "load_mode" "auto"
  return {
    hostModelRamMgb       := ← getNatField j "host_model_ram_mgb"
    mappedResidentMgb     := ← getNatField j "mapped_resident_mgb"
    visionRamMgb          := ← getNatField j "vision_ram_mgb"
    promptCacheRamMgb     := ← getNatField j "prompt_cache_ram_mgb"
    kvRamMgb              := ← getNatField j "kv_ram_mgb"
    runtimeRamOverheadMgb := ← getNatField j "runtime_ram_overhead_mgb"
    recurrentRamMgb       := ← getNatField j "recurrent_ram_mgb"
    moeCacheHostRamMgb    := ← getNatField j "moe_cache_host_ram_mgb" 0
    deviceModelVramMgb    := ← getNatField j "device_model_vram_mgb"
    visionVramMgb         := ← getNatField j "vision_vram_mgb"
    draftVramMgb          := ← getNatField j "draft_vram_mgb"
    draftKvVramMgb        := ← getNatField j "draft_kv_vram_mgb" 0
    moeCacheVramMgb       := ← getNatField j "moe_cache_vram_mgb" 0
    kvVramMgb             := ← getNatField j "kv_vram_mgb"
    recurrentVramMgb      := ← getNatField j "recurrent_vram_mgb"
    runtimeVramOverheadMgb := ← getNatField j "runtime_vram_overhead_mgb"
    batchVramOverheadMgb  := ← getNatField j "batch_vram_overhead_mgb"
    nParallel             := ← getNatField j "n_parallel" 1
    hasNCpuMoe            := ← getBoolField j "has_n_cpu_moe" false
    ctx                   := ← getNatField j "ctx"
    batch                 := ← getNatField j "batch" 256
    ubatch                := ← getNatField j "ubatch" 128
    adaptiveMemory        := ← getBoolField j "adaptive_memory" false
    disableVision         := ← getBoolField j "disable_vision" false
    disableDraft          := ← getBoolField j "disable_draft" false
    loadMode              := strToLoadMode lmStr
    noMmap                := ← getBoolField j "no_mmap" false
    mlock                 := ← getBoolField j "mlock" false
    stage                 := ← getNatField j "stage" 0
  }

private def parseSystemFreeMem (j : Json) : Except String SystemFreeMem := do
  return {
    freeRamMgb  := ← getNatField j "free_ram_mgb"
    freeVramMgb := ← getNatField j "free_vram_mgb"
  }

private def parseSafetyBands (j : Json) : Except String SafetyBands := do
  return {
    ramSafetyMgb       := ← getNatField j "ram_safety_mgb"
    moeVramSafetyMgb   := ← getNatField j "moe_vram_safety_mgb"
    denseVramSafetyMgb := ← getNatField j "dense_vram_safety_mgb"
  }

private def parseProfileSpec (j : Json) : Except String ProfileSpec := do
  return {
    id                     := ← getStrField j "id"
    patterns               := ← getStrListField j "patterns"
    archFallback           := ← getStrListField j "arch_fallback"
    runtimeBlockReason     := ← getStrField j "runtime_block_reason"
    requiredRuntimeMarkers := ← getStrListField j "required_runtime_markers"
    archAuthoritative      := ← getBoolField j "arch_authoritative"
  }

private def candidateResultToJson (c : CandidateCfg) : Json :=
  Json.mkObj [
    ("ctx", toJson c.ctx),
    ("batch", toJson c.batch),
    ("ubatch", toJson c.ubatch),
    ("adaptive_memory", toJson c.adaptiveMemory),
    ("disable_vision", toJson c.disableVision),
    ("disable_draft", toJson c.disableDraft),
    ("load_mode", toJson (loadModeToStr c.loadMode)),
    ("no_mmap", toJson c.noMmap),
    ("mlock", toJson c.mlock),
    ("stage", toJson c.stage)
  ]

private def handleRequest (req : Json) : Except String Json := do
  let op : String ← req.getObjValAs? String "op"
  match op with
  | "split_layers" =>
    let layerBytes : List Nat ← req.getObjValAs? (List Nat) "layer_bytes"
    let caps : List Nat ← req.getObjValAs? (List Nat) "caps"
    let counts := splitLayersByBytes layerBytes caps
    return Json.mkObj [("counts", toJson counts)]
  | "pick_kv_quant" =>
    let targetCtx ← getNatField req "target_ctx"
    let modelMaxCtx ← getNatField req "model_max_ctx"
    let budgetUnits ← getNatField req "budget_units"
    let baseKv ← getNatField req "base_kv"
    let baseK ← getNatField req "base_k"
    let baseV ← getNatField req "base_v"
    let turbo ← getBoolField req "turbo"
    let forceK ← getOptKvField req "force_k"
    let forceV ← getOptKvField req "force_v"
    let allowQ2 ← getBoolField req "allow_q2" false
    let (k, v) := pickKvQuant targetCtx modelMaxCtx budgetUnits baseKv baseK baseV turbo forceK forceV allowQ2
    return Json.mkObj [("k", toJson (kvQuantToStr k)), ("v", toJson (kvQuantToStr v))]
  | "plan_moe_cache" =>
    let inp : MoeCacheInput := {
      isMoe                := ← getBoolField req "is_moe"
      hasGpu               := ← getBoolField req "has_gpu"
      unifiedMemory        := ← getBoolField req "unified_memory"
      totalExpertMib       := ← getNatField req "total_expert_mib"
      cpuExpertMib         := ← getNatField req "cpu_expert_mib"
      freeVramForCacheMib  := ← getNatField req "free_vram_for_cache_mib"
      freeRamForCacheMib   := ← getNatField req "free_ram_for_cache_mib"
      supportsDeviceCache  := ← getBoolField req "supports_device_cache"
      supportsHostCache    := ← getBoolField req "supports_host_cache"
      supportsCpuShare     := ← getBoolField req "supports_cpu_share"
      storageIsFastSsd     := ← getBoolField req "storage_is_fast_ssd"
      isCapacityMode       := ← getBoolField req "is_capacity_mode"
      enableHostOptIn      := ← getBoolField req "enable_host_opt_in"
      autoSize             := ← getBoolField req "auto_size"
      requestedDeviceMib   := ← getNatField req "requested_device_mib"
      requestedHostMib     := ← getNatField req "requested_host_mib"
      requestedCpuShareBps := ← getNatField req "requested_cpu_share_bps"
    }
    let res := planMoeCache inp
    return Json.mkObj [
      ("device_mib", toJson res.deviceMib),
      ("host_mib", toJson res.hostMib),
      ("cpu_share_bps", toJson res.cpuShareBps),
      ("disk_backed_experts_mib", toJson res.diskBackedExpertsMib)
    ]
  | "moe_cache_flags" =>
    let deviceMib ← getNatField req "device_mib"
    let hostMib ← getNatField req "host_mib"
    let cpuShareBps ← getNatField req "cpu_share_bps"
    let supportsDevice ← getBoolField req "supports_device"
    let supportsHost ← getBoolField req "supports_host"
    let supportsCpuShare ← getBoolField req "supports_cpu_share"
    let flags := emitMoeCacheFlagNames deviceMib hostMib cpuShareBps supportsDevice supportsHost supportsCpuShare
    return Json.mkObj [("flags", toJson flags)]
  | "q2_auto_eligible" =>
    let backend := strToBackendKind (← getStrField req "backend" "unknown")
    let binarySupportsQ2 ← getBoolField req "binary_supports_q2"
    let flashAttn ← getBoolField req "flash_attn"
    let headDims64Aligned ← getBoolField req "head_dims_64_aligned"
    let experimentalOptIn ← getBoolField req "experimental_opt_in"
    let isTurbo ← getBoolField req "is_turbo"
    let ok := q2AutoEligible backend binarySupportsQ2 flashAttn headDims64Aligned experimentalOptIn isTurbo
    return Json.mkObj [("eligible", toJson ok)]
  | "adaptive_eligible" =>
    let spansVal ← req.getObjVal? "expert_spans"
    let expertSpans : Option (List Nat) ← match spansVal with
      | Json.null => pure none
      | v => do
        let xs : List Nat ← fromJson? v
        pure (some xs)
    let inp : EligibilityInput := {
      isWindows         := ← getBoolField req "is_windows"
      gpuCount          := ← getNatField req "gpu_count"
      hasUnifiedMemory  := ← getBoolField req "has_unified_memory"
      isVulkanGpu0      := ← getBoolField req "is_vulkan_gpu0"
      totalVramMgb      := ← getNatField req "total_vram_mgb"
      totalRamMgb       := ← getNatField req "total_ram_mgb"
      placementSizeMgb  := ← getNatField req "placement_size_mgb"
      freeVramMgb       := ← getNatField req "free_vram_mgb"
      readLazySizeBytes := ← getNatField req "read_lazy_size_bytes"
      nLayers           := ← getNatField req "n_layers"
      expertSpans       := expertSpans
      modelSizeBytes    := ← getNatField req "model_size_bytes"
      isExcludedArch    := ← getBoolField req "is_excluded_arch"
    }
    return Json.mkObj [("eligible", toJson (eligible inp))]
  | "adaptive_fits" =>
    let cfg ← parseCandidateCfg (← req.getObjVal? "cfg")
    let sys ← parseSystemFreeMem (← req.getObjVal? "sys")
    let safety ← parseSafetyBands (← req.getObjVal? "safety")
    return Json.mkObj [("fits", toJson (fits cfg sys safety))]
  | "adaptive_plan" =>
    let stagesArr : Array Json ← req.getObjValAs? (Array Json) "stages"
    if stagesArr.size ≠ 4 then
      .error "stages must have length 4"
    else
      let mut parsed : Array (Option CandidateCfg) := #[]
      for item in stagesArr do
        match item with
        | Json.null => parsed := parsed.push none
        | j => parsed := parsed.push (some (← parseCandidateCfg j))
      let sys ← parseSystemFreeMem (← req.getObjVal? "sys")
      let safety ← parseSafetyBands (← req.getObjVal? "safety")
      let hasMmproj ← getBoolField req "has_mmproj"
      let isWindows ← getBoolField req "is_windows"
      let forceMlock ← getBoolField req "force_mlock"
      let compute : Fin 4 → Option CandidateCfg := fun s =>
        parsed.getD s.val none
      match plan compute sys safety hasMmproj isWindows forceMlock with
      | none => return Json.mkObj [("result", Json.null)]
      | some c => return Json.mkObj [("result", candidateResultToJson c)]
  | "gpu_usable_cap" =>
    let totalMib ← getNatField req "total_mib"
    let freeMib ← getNatField req "free_mib"
    let isPrimary ← getBoolField req "is_primary"
    return Json.mkObj [("usable_mib", toJson (gpuUsableCapMib totalMib freeMib isPrimary))]
  | "moe_exact_placement" =>
    let expertLayers : List Nat ← req.getObjValAs? (List Nat) "expert_layers"
    let inp : MoeExactInput := {
      modelSize    := ← getNatField req "model_size"
      freeVram     := ← getNatField req "free_vram"
      freeRam      := ← getNatField req "free_ram"
      vramSafety   := ← getNatField req "vram_safety"
      batchReserve := ← getNatField req "batch_reserve"
      headroomAbs  := ← getNatField req "headroom_abs"
      rawKvReserve := ← getNatField req "raw_kv_reserve"
      fixedCpu     := ← getNatField req "fixed_cpu"
      expertLayers := expertLayers
    }
    match moeExactPlacement inp with
    | none => return Json.mkObj [("result", Json.null)]
    | some c =>
      return Json.mkObj [("result", Json.mkObj [
        ("n_cpu_moe", toJson c.nCpuMoe),
        ("gpu_units", toJson c.gpuUnits),
        ("cpu_units", toJson c.cpuUnits),
        ("full_offload", toJson c.fullOffload)
      ])]
  | "dense_two_pool" =>
    let inp : DenseTwoPoolInput := {
      nLayers          := ← getNatField req "n_layers"
      perLayer         := ← getNatField req "per_layer"
      residualOverhead := ← getNatField req "residual_overhead"
      fullHeadroom     := ← getNatField req "full_headroom"
      usableVram       := ← getNatField req "usable_vram"
      hostUsableRam    := ← getNatField req "host_usable_ram"
      kvReserve        := ← getNatField req "kv_reserve"
    }
    match denseTwoPoolFeasible inp with
    | none => return Json.mkObj [("result", Json.null)]
    | some c =>
      return Json.mkObj [("result", Json.mkObj [
        ("ngl", toJson c.ngl),
        ("layers_on_gpu", toJson c.layersOnGpu),
        ("model_vram", toJson c.modelVram),
        ("model_ram", toJson c.modelRam),
        ("full", toJson c.full)
      ])]
  | "resolve_target" =>
    let cli ← getOptStrField req "cli"
    let prof ← getOptStrField req "profile"
    let deflt ← getOptStrField req "default"
    let res := resolvePerformanceTarget cli prof deflt
    return Json.mkObj [("target", toJson (perfTargetToStr res))]
  | "match_profile" =>
    let modelName ← getStrField req "model_name"
    let arch ← getStrField req "arch"
    let profArr : Array Json ← req.getObjValAs? (Array Json) "profiles"
    let mut profs : List ProfileSpec := []
    for item in profArr do
      profs := profs ++ [← parseProfileSpec item]
    let chosen := matchProfile modelName profs arch
    return Json.mkObj [("id", toJson chosen.id)]
  | "build_spec_types" =>
    let useIntegrated ← getBoolField req "use_integrated"
    let extSpec ← strToExtSpec (← getStrField req "ext_spec")
    let enableNgram ← getBoolField req "enable_ngram"
    let ngramMethod ← strToNgramMethod (← getStrField req "ngram_method" "ngram-mod")
    let ts := buildSpecTypes useIntegrated extSpec enableNgram ngramMethod
    return Json.mkObj [("spec_types", toJson ts)]
  | "veto_mlock" =>
    let cfg : LoadConfig := {
      loadMode := strToLoadMode (← getStrField req "load_mode" "auto")
      mlock    := ← getBoolField req "mlock"
      noMmap   := ← getBoolField req "no_mmap"
    }
    let hasGpus ← getBoolField req "has_gpus"
    let forceMlock ← getBoolField req "force_mlock"
    let build ← getOptNatField req "build"
    let (out, vetoed) := vetoUnsafeMlock cfg hasGpus forceMlock build
    return Json.mkObj [
      ("load_mode", toJson (loadModeToStr out.loadMode)),
      ("mlock", toJson out.mlock),
      ("no_mmap", toJson out.noMmap),
      ("vetoed", toJson vetoed)
    ]
  | "control_api_step" =>
    let stJson ← req.getObjVal? "state"
    let activeModel ← getOptStrField stJson "active_model"
    let activeRuntime ← getOptStrField stJson "active_runtime"
    let backendUrl ← getOptStrField stJson "backend_url"
    let loadingModel ← getOptStrField stJson "loading_model"
    let inflight ← getNatField stJson "inflight"
    let pendingVal ← stJson.getObjVal? "pending_switch"
    let pendingSwitch : Option (String × Option ActiveSnapshot) ← match pendingVal with
      | Json.null => pure none
      | pj => do
        let pm ← getStrField pj "model_id"
        let snapVal ← pj.getObjVal? "snapshot"
        let snapOpt : Option ActiveSnapshot ← match snapVal with
          | Json.null => pure none
          | sj => do
            let sm ← getStrField sj "model_id"
            let sr ← getStrField sj "runtime_id"
            let su ← getStrField sj "backend_url"
            pure (some { modelId := sm, runtimeId := sr, backendUrl := su })
        pure (some (pm, snapOpt))
    let st : ApiState := {
      activeModel, activeRuntime, backendUrl, loadingModel, inflight, pendingSwitch
    }
    let actJson ← req.getObjVal? "action"
    let kind ← getStrField actJson "kind"
    let action : Action ← match kind with
      | "start_switch" => do
        let m ← getStrField actJson "model_id"
        let r ← getOptStrField actJson "runtime_id"
        pure (.startSwitch m r)
      | "finish_switch_ok" => do
        let m ← getStrField actJson "model_id"
        let u ← getStrField actJson "backend_url"
        let r ← getStrField actJson "runtime_id"
        pure (.finishSwitchOk m u r)
      | "finish_switch_fail" => do
        let m ← getStrField actJson "model_id"
        let unt ← getBoolField actJson "backend_untouched"
        pure (.finishSwitchFail m unt)
      | "clear_active" => do
        let fm ← getOptStrField actJson "model_id"
        pure (.clearActive fm)
      | "acquire_lease" => pure .acquireLease
      | "release_lease" => pure .releaseLease
      | "stop_active" => pure .stopActive
      | other => .error s!"unknown action kind: {other}"
    let rejectToStr : RejectCode → String
      | .modelBusy        => "model_busy"
      | .noActiveModel    => "no_active_model"
      | .switchInProgress => "switch_in_progress"
      | .noPendingSwitch  => "no_pending_switch"
      | .invalidBackend   => "invalid_backend"
    let optStrJson : Option String → Json
      | none => Json.null
      | some s => toJson s
    let stateToJson (ns : ApiState) : Json :=
      let pendJson : Json := match ns.pendingSwitch with
        | none => Json.null
        | some (pm, snapOpt) =>
          let sj : Json := match snapOpt with
            | none => Json.null
            | some sn => Json.mkObj [
                ("model_id", toJson sn.modelId),
                ("runtime_id", toJson sn.runtimeId),
                ("backend_url", toJson sn.backendUrl)
              ]
          Json.mkObj [("model_id", toJson pm), ("snapshot", sj)]
      Json.mkObj [
        ("active_model", optStrJson ns.activeModel),
        ("active_runtime", optStrJson ns.activeRuntime),
        ("backend_url", optStrJson ns.backendUrl),
        ("loading_model", optStrJson ns.loadingModel),
        ("inflight", toJson ns.inflight),
        ("pending_switch", pendJson)
      ]
    match step st action with
    | .ok ns =>
      return Json.mkObj [("status", toJson "ok"), ("state", stateToJson ns)]
    | .rejected code =>
      return Json.mkObj [("status", toJson "rejected"), ("code", toJson (rejectToStr code))]
  | other => .error s!"unknown op: {other}"

partial def loop (stdin : IO.FS.Stream) (stdout : IO.FS.Stream) : IO Unit := do
  let line ← stdin.getLine
  if line.isEmpty then
    return ()
  let trimmed := line.trimAscii.toString
  if !trimmed.isEmpty then
    let resp : Json :=
      match Json.parse trimmed with
      | .error err => Json.mkObj [("error", toJson err)]
      | .ok j =>
        match handleRequest j with
        | .error err => Json.mkObj [("error", toJson err)]
        | .ok out => out
    stdout.putStrLn resp.compress
    stdout.flush
  loop stdin stdout

end AutoTunerFormal.Oracle

def main : IO Unit := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  AutoTunerFormal.Oracle.loop stdin stdout
