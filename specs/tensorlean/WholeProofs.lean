import WholeKernel
import Std.Tactic.BVDecide
namespace Server60.Whole

private def gateSource := include_str "gate-whole.ptx"
private def pairedSource := include_str "paired-whole.ptx"
private def verifySource := include_str "verify-whole.ptx"

theorem gate_all_store_paths : ∃ k, parseEntry gateSource = .ok k ∧ StorePathsGuarded k :=
  certifiedOwnership (by native_decide)
theorem paired_all_store_paths : ∃ k, parseEntry pairedSource = .ok k ∧ StorePathsGuarded k :=
  certifiedOwnership (by native_decide)
theorem verify_all_store_paths : ∃ k, parseEntry verifySource = .ok k ∧ StorePathsGuarded k :=
  certifiedOwnership (by native_decide)

theorem gate_all_store_expressions : allStoreExpressions gateSource = true := by native_decide
theorem paired_all_store_expressions : allStoreExpressions pairedSource = true := by native_decide
theorem verify_all_store_expressions : allStoreExpressions verifySource = true := by native_decide

-- A reciprocal changed from round-to-nearest to approximate still parses,
-- but it would violate the rounding model used in the bounded proof.
private def rejectsApproxRecip (src : String) : Bool :=
  let mutant := src.replace "rcp.rn.ftz" "rcp.approx.ftz"
  (parseEntry mutant).isOk && !allStoreExpressions mutant

theorem gate_rejects_approx_recip : rejectsApproxRecip gateSource = true := by native_decide
theorem paired_rejects_approx_recip : rejectsApproxRecip pairedSource = true := by native_decide
theorem verify_rejects_approx_recip : rejectsApproxRecip verifySource = true := by native_decide

-- Reverse the lane predicate at a real store guard. Both mutants must translate.
private def bypassRejected (source before after : String) : Bool := Id.run do
  let .ok k := parseEntry (source.replace before after) | return false
  return !storeCoverage k (k.name.contains "grouped_expert")

theorem reject_gate_store_bypass :
    bypassRejected gateSource "@%p96 bra" "@!%p96 bra" = true := by native_decide
theorem reject_verify_store_bypass :
    bypassRejected verifySource "@%p305 bra" "@!%p305 bra" = true := by native_decide

-- Entry-to-ret, including input loads, shuffles, the two projections, SwiGLU
-- and the BF16 store. Check the exact output in TensorLean's ideal semantics.
private def outputCheck (source : String) (corrupt : Bool) : Bool := Id.run do
  let grouped := source.contains "grouped_expert_kernel"
  let addr := if grouped then "[%rd39]" else "[%rd191]"
  let text := if corrupt then source.replace (addr ++ ", %rs") ((addr.dropEnd 1).toString ++ "+2], %rs") else source
  let .ok k := parseEntry text | return false
  match fixture k grouped 256 (if grouped then 6 else 1) true [0] with
  | .ok _ => return !corrupt
  | .error e => return corrupt && e.startsWith "missing output for slot"

theorem gate_entry_output : outputCheck gateSource false = true := by native_decide
theorem verify_entry_output : outputCheck verifySource false = true := by native_decide
theorem reject_gate_store_offset : outputCheck gateSource true = true := by native_decide
theorem reject_verify_store_offset : outputCheck verifySource true = true := by native_decide

private def packIQ1Words (first second : BitVec 16) : BitVec 32 :=
  first.zeroExtend 32 ||| (second.zeroExtend 32 <<< 16)

theorem paired_word_halves (first second : BitVec 16) :
    (packIQ1Words first second).extractLsb' 0 16 = first ∧
    (packIQ1Words first second).extractLsb' 16 16 = second := by
  unfold packIQ1Words
  bv_decide

theorem paired_code_bytes (first second : BitVec 16) :
    (packIQ1Words first second).extractLsb' 0 8 = first.extractLsb' 0 8 ∧
    (packIQ1Words first second).extractLsb' 8 8 = first.extractLsb' 8 8 ∧
    (packIQ1Words first second).extractLsb' 16 8 = second.extractLsb' 0 8 ∧
    (packIQ1Words first second).extractLsb' 24 8 = second.extractLsb' 8 8 := by
  unfold packIQ1Words
  bv_decide

-- Both bytes read by every lane stay inside their native 50-byte block.
-- All three shuffle selectors refer to original lanes 0..24.
theorem paired_halfword_bounds (block lane : Nat) (hb : block < 20) (hl : lane < 32) :
    50 * block + 2 * min lane 24 + 1 < 1000 ∧
    min (1 + lane / 2) 24 = 1 + lane / 2 ∧
    min (17 + lane / 4) 24 = 17 + lane / 4 := by omega

-- Move the second gate load back one halfword into the preceding block.
-- The model-width run must translate, reach its store, and write a wrong value.
private def wrongPairedWord : Bool := Id.run do
  let source := pairedSource.replace "%rd94, %rd93, 50;" "%rd94, %rd93, 48;"
  let .ok k := parseEntry source | return false
  match fixture k false 5120 1 true [0] with
  | .error e => return e.startsWith "wrong output at slot"
  | .ok _ => return false

theorem reject_paired_gate_halfword_offset : wrongPairedWord = true := by native_decide

end Server60.Whole
