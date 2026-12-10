#!/usr/bin/env bash
set -euo pipefail

# Exhaustively model-check all TLA+ state machines under specs/ using `everystate`,
# and confirm every broken-mutation config still fails with its expected exit code.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if ! command -v everystate >/dev/null 2>&1; then
  echo "ERROR: everystate binary not found on PATH (install with: cargo install everystate)" >&2
  exit 127
fi

echo "=== everystate formal verification ($(everystate --version 2>/dev/null || echo 'everystate')) ==="

check_pass() {
  local label="$1"
  local cfg="$2"
  local spec="$3"
  local workers="${4:-auto}"
  local out rc
  set +e
  if [[ "$workers" == "1" ]]; then
    out="$(everystate -json -config "$cfg" "$spec" 2>&1)"
  else
    out="$(everystate -json -workers "$workers" -config "$cfg" "$spec" 2>&1)"
  fi
  rc=$?
  set -e
  local last_line
  last_line="$(printf '%s\n' "$out" | tail -n 1)"
  if (( rc != 0 )); then
    echo "FAIL [$label] expected exit 0, got $rc: $last_line" >&2
    exit 1
  fi
  local distinct depth
  distinct="$(printf '%s\n' "$last_line" | jq -r '.distinct // "?"')"
  depth="$(printf '%s\n' "$last_line" | jq -r '.depth // "?"')"
  printf "  PASS  %-26s distinct=%-6s depth=%s\n" "$label" "$distinct" "$depth"
}

check_expected_fail() {
  local label="$1"
  local cfg="$2"
  local spec="$3"
  local want_rc="$4"
  local want_status="$5"
  local out rc
  set +e
  out="$(everystate -json -config "$cfg" "$spec" 2>&1)"
  rc=$?
  set -e
  local last_line
  last_line="$(printf '%s\n' "$out" | tail -n 1)"
  local got_status got_name depth
  got_status="$(printf '%s\n' "$last_line" | jq -r '.status // "?"')"
  got_name="$(printf '%s\n' "$last_line" | jq -r '.name // "-"' )"
  depth="$(printf '%s\n' "$last_line" | jq -r '.depth // "?"')"
  if (( rc != want_rc )) || [[ "$got_status" != "$want_status" ]]; then
    echo "FAIL [$label] expected rc=$want_rc status=$want_status, got rc=$rc status=$got_status ($last_line)" >&2
    exit 1
  fi
  printf "  CAUGHT %-25s status=%-9s prop=%-22s depth=%s\n" "$label" "$got_status" "$got_name" "$depth"
}

# 1. Fixed designs must pass safety, deadlock-freedom, and temporal liveness.
check_pass "RigEngine (3-slot)"     specs/RigEngine.cfg         specs/RigEngine.tla   auto
check_pass "RigEngine (liveness)"   specs/RigEngineLiveness.cfg specs/RigEngine.tla   1
check_pass "GgufPrefillHandoff"     specs/GgufPrefillHandoff.cfg specs/GgufPrefillHandoff.tla auto
check_pass "GgufPrefillKv"          specs/GgufPrefillKv.cfg      specs/GgufPrefillKv.tla auto
check_pass "GgufGpuExpertStage"     specs/GgufGpuExpertStage.cfg specs/GgufGpuExpertStage.tla auto
check_pass "GgufLiveExperts" specs/GgufLiveExperts.cfg specs/GgufLiveExperts.tla auto
check_pass "GgufColdSlabs (1 bank)" specs/GgufColdSlabs1.cfg specs/GgufColdSlabs.tla auto
check_pass "GgufColdSlabs (2 banks)" specs/GgufColdSlabs2.cfg specs/GgufColdSlabs.tla auto
check_pass "PrefixChunkCharge" specs/PrefixChunkCharge.cfg specs/PrefixChunkCharge.tla auto
check_pass "PrefillPriority" specs/PrefillPriority.cfg specs/PrefillPriority.tla auto
check_pass "SchedulerLane (3-slot)"   specs/SchedulerLane.cfg       specs/SchedulerLane.tla auto
check_pass "ResponsesSse"             specs/ResponsesSse.cfg        specs/ResponsesSse.tla  auto
check_pass "StreamPrinter"            specs/StreamPrinter.cfg          specs/StreamPrinter.tla       auto
check_pass "PromptLogits" specs/PromptLogits.cfg specs/PromptLogits.tla auto
check_pass "PrefixCacheThinking"      specs/PrefixCacheThinking.cfg    specs/PrefixCacheThinking.tla auto
check_pass "ChatCompletionsSse"       specs/ChatCompletionsSse.cfg     specs/ChatCompletionsSse.tla  auto
check_pass "HttpApiSurface"           specs/HttpApiSurface.cfg         specs/HttpApiSurface.tla      auto
check_pass "HttpApiSurface (liveness)" specs/HttpApiSurfaceLiveness.cfg specs/HttpApiSurface.tla     1
check_pass "KvCachePool"              specs/KvCachePool.cfg            specs/KvCachePool.tla         auto
check_pass "ExpertHotSwap"            specs/ExpertHotSwap.cfg          specs/ExpertHotSwap.tla       auto
check_pass "ExpertHotSwap (liveness)" specs/ExpertHotSwapLiveness.cfg  specs/ExpertHotSwap.tla       1
check_pass "DsmlParser"               specs/DsmlParser.cfg             specs/DsmlParser.tla          auto
check_pass "IdleWarmup"               specs/IdleWarmup.cfg             specs/IdleWarmup.tla          auto
check_pass "IdleWarmup (liveness)"    specs/IdleWarmupLiveness.cfg     specs/IdleWarmup.tla          1
check_pass "VisionCache"              specs/VisionCache.cfg            specs/VisionCache.tla         auto
check_pass "GgufDecodeRing"           specs/GgufDecodeRing.cfg         specs/GgufDecodeRing.tla      auto
check_pass "KvHostPin"                specs/KvHostPin.cfg              specs/KvHostPin.tla           auto

# 2. Broken-mutation configs must keep catching their exact real-world bugs.
check_expected_fail "RigEngineDeadlock"            specs/RigEngineDeadlock.cfg            specs/RigEngine.tla         11 deadlock
check_expected_fail "RigEngineCurrent"             specs/RigEngineCurrent.cfg             specs/RigEngine.tla         12 invariant
check_expected_fail "GgufPrefillHandoffBrokenOverwrite" specs/GgufPrefillHandoffBrokenOverwrite.cfg specs/GgufPrefillHandoff.tla 12 invariant
check_expected_fail "GgufPrefillHandoffBrokenIngress" specs/GgufPrefillHandoffBrokenIngress.cfg specs/GgufPrefillHandoff.tla 12 invariant
check_expected_fail "GgufPrefillHandoffBrokenWindow" specs/GgufPrefillHandoffBrokenWindow.cfg specs/GgufPrefillHandoff.tla 12 invariant
check_expected_fail "GgufPrefillHandoffBrokenEngram" specs/GgufPrefillHandoffBrokenEngram.cfg specs/GgufPrefillHandoff.tla 12 invariant
check_expected_fail "GgufPrefillKvBrokenPublish" specs/GgufPrefillKvBrokenPublish.cfg specs/GgufPrefillKv.tla 12 invariant
check_expected_fail "GgufPrefillKvBrokenOverwrite" specs/GgufPrefillKvBrokenOverwrite.cfg specs/GgufPrefillKv.tla 12 invariant
check_expected_fail "GgufGpuExpertStageBrokenCopy" specs/GgufGpuExpertStageBrokenCopy.cfg specs/GgufGpuExpertStage.tla 12 invariant
check_expected_fail "GgufGpuExpertStageBrokenReuse" specs/GgufGpuExpertStageBrokenReuse.cfg specs/GgufGpuExpertStage.tla 12 invariant
check_expected_fail "GgufDecodeRingBrokenStart" specs/GgufDecodeRingBrokenStart.cfg specs/GgufDecodeRing.tla 12 invariant
check_expected_fail "GgufDecodeRingBrokenDone" specs/GgufDecodeRingBrokenDone.cfg specs/GgufDecodeRing.tla 12 invariant
check_expected_fail "GgufDecodeRingBrokenUsed" specs/GgufDecodeRingBrokenUsed.cfg specs/GgufDecodeRing.tla 12 invariant
check_expected_fail "GgufLiveExpertsBrokenEarlyPublish" specs/GgufLiveExpertsBrokenEarlyPublish.cfg specs/GgufLiveExperts.tla 12 invariant
check_expected_fail "GgufColdSlabsBrokenOverwrite" specs/GgufColdSlabsBrokenOverwrite.cfg specs/GgufColdSlabs.tla 12 invariant
check_expected_fail "PrefixChunkChargeBrokenDouble" specs/PrefixChunkChargeBrokenDouble.cfg specs/PrefixChunkCharge.tla 12 invariant
check_expected_fail "PrefixChunkChargeBrokenDrop" specs/PrefixChunkChargeBrokenDrop.cfg specs/PrefixChunkCharge.tla 12 invariant
check_expected_fail "PrefillPriorityBrokenRotation" specs/PrefillPriorityBrokenRotation.cfg specs/PrefillPriority.tla 12 invariant
check_expected_fail "SchedulerLaneBroken"            specs/SchedulerLaneBroken.cfg            specs/SchedulerLane.tla       12 invariant
check_expected_fail "SchedulerLaneBrokenPairSeed"    specs/SchedulerLaneBrokenPairSeed.cfg    specs/SchedulerLane.tla       12 invariant
check_expected_fail "SchedulerLaneBrokenPipelineSeed"    specs/SchedulerLaneBrokenPipelineSeed.cfg    specs/SchedulerLane.tla       12 invariant
check_expected_fail "ResponsesSseBroken"             specs/ResponsesSseBroken.cfg             specs/ResponsesSse.tla        12 invariant
check_expected_fail "StreamPrinterBroken"            specs/StreamPrinterBroken.cfg            specs/StreamPrinter.tla       12 invariant
check_expected_fail "PromptLogitsBrokenPrefix" specs/PromptLogitsBrokenPrefix.cfg specs/PromptLogits.tla 12 invariant
check_expected_fail "PromptLogitsBrokenDraw" specs/PromptLogitsBrokenDraw.cfg specs/PromptLogits.tla 12 invariant
check_expected_fail "PromptLogitsBrokenSeed" specs/PromptLogitsBrokenSeed.cfg specs/PromptLogits.tla 12 invariant
check_expected_fail "PromptLogitsBrokenBudget" specs/PromptLogitsBrokenBudget.cfg specs/PromptLogits.tla 12 invariant
check_expected_fail "PrefixCacheThinkingBrokenSnap"  specs/PrefixCacheThinkingBrokenSnap.cfg  specs/PrefixCacheThinking.tla 12 invariant
check_expected_fail "PrefixCacheThinkingBrokenEvict" specs/PrefixCacheThinkingBrokenEvict.cfg specs/PrefixCacheThinking.tla 12 invariant
check_expected_fail "ChatCompletionsSseBroken"       specs/ChatCompletionsSseBroken.cfg       specs/ChatCompletionsSse.tla  12 invariant
check_expected_fail "HttpApiSurfaceBrokenReload"     specs/HttpApiSurfaceBrokenReload.cfg     specs/HttpApiSurface.tla      12 invariant
check_expected_fail "HttpApiSurfaceBrokenValidation" specs/HttpApiSurfaceBrokenValidation.cfg specs/HttpApiSurface.tla      12 invariant
check_expected_fail "KvCachePoolBrokenEvictPinned"   specs/KvCachePoolBrokenEvictPinned.cfg   specs/KvCachePool.tla         12 invariant
check_expected_fail "KvCachePoolBrokenStaleHash"     specs/KvCachePoolBrokenStaleHash.cfg     specs/KvCachePool.tla         12 invariant
check_expected_fail "ExpertHotSwapBrokenPatchOrder"  specs/ExpertHotSwapBrokenPatchOrder.cfg  specs/ExpertHotSwap.tla       12 invariant
check_expected_fail "ExpertHotSwapBrokenNoLazyBack"  specs/ExpertHotSwapBrokenNoLazyBack.cfg  specs/ExpertHotSwap.tla       12 invariant
check_expected_fail "DsmlParserBrokenEof"            specs/DsmlParserBrokenEof.cfg            specs/DsmlParser.tla          12 invariant
check_expected_fail "DsmlParserBrokenLeak"           specs/DsmlParserBrokenLeak.cfg           specs/DsmlParser.tla          12 invariant
check_expected_fail "IdleWarmupBrokenNoPreempt"      specs/IdleWarmupBrokenNoPreempt.cfg      specs/IdleWarmup.tla          12 invariant
check_expected_fail "IdleWarmupBrokenDirtySlot0"     specs/IdleWarmupBrokenDirtySlot0.cfg     specs/IdleWarmup.tla          12 invariant
check_expected_fail "VisionCacheBrokenCap"           specs/VisionCacheBrokenCap.cfg             specs/VisionCache.tla         12 invariant
check_expected_fail "VisionCacheBrokenArena"         specs/VisionCacheBrokenArena.cfg           specs/VisionCache.tla         12 invariant
check_expected_fail "KvHostPinBrokenEarlyAdmit"      specs/KvHostPinBrokenEarlyAdmit.cfg        specs/KvHostPin.tla           12 invariant
check_expected_fail "KvHostPinBrokenNoPin"           specs/KvHostPinBrokenNoPin.cfg             specs/KvHostPin.tla           12 invariant

echo "=== All 27 spec configurations (including 4 liveness checks) + 44 mutation checks verified ==="
