import WholeKernel
namespace Server60.Whole

private def gateSource := include_str "gate-whole.ptx"
private def verifySource := include_str "verify-whole.ptx"

theorem gate_all_store_paths : ∃ k, parseEntry gateSource = .ok k ∧ StorePathsGuarded k :=
  certifiedOwnership (by native_decide)
theorem verify_all_store_paths : ∃ k, parseEntry verifySource = .ok k ∧ StorePathsGuarded k :=
  certifiedOwnership (by native_decide)

theorem gate_all_store_expressions : allStoreExpressions gateSource = true := by native_decide
theorem verify_all_store_expressions : allStoreExpressions verifySource = true := by native_decide

-- A reciprocal changed from round-to-nearest to approximate still parses,
-- but it would violate the rounding model used in the bounded proof.
private def rejectsApproxRecip (src : String) : Bool :=
  let mutant := src.replace "rcp.rn.ftz" "rcp.approx.ftz"
  (parseEntry mutant).isOk && !allStoreExpressions mutant

theorem gate_rejects_approx_recip : rejectsApproxRecip gateSource = true := by native_decide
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

end Server60.Whole
