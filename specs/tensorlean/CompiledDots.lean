import WholeKernel
import IQ1Row
open PtxSem.Semantics Server60.Bounds
namespace Server60.Whole

-- A block consumes eight products (one ordered chain or two interleaved
-- chains), then folds the block into its lane accumulator with a scaled FMA.
-- Follow the incoming register definitions through each straight-line region.
private def blockOrder (p : Program) (pcs : Array Nat) : Option Bool := do
  guard (pcs.size == 9)
  let first : Nat ← pcs[0]?
  let last : Nat ← pcs[8]?
  let op : GInstr ← p[first]?
  let .ffma _ .f32 _ _ _ (.reg z) := op.instr | none
  let defPC ← singleDef p B32 z.idx
  guard (defPC < first && dominates p defPC first)
  let some {instr := .mov (.bits .w32) _ (.imm 0), guard := none, ..} := p[defPC]? | none
  -- Verify that no branch can enter the arithmetic region mid-chain.
  guard (p.all fun op => match op.instr with
    | .bra dest => !(first < dest && dest ≤ last)
    | _ => true)
  let mut env : Nat → Option Expr := fun i => if i == z.idx then some .zero else none
  let mut index := 0
  for pc in [first:last] do
    let op ← p[pc]?
    guard op.guard.isNone
    match op.instr with
    | .ffma m .f32 dst (.reg _) (.reg _) (.reg r) =>
      guard (m == {rnd := some .rn, ftz := true : FMods})
      let v ← env r.idx
      env := upd env dst.idx (some (.mac (.quant index) (.input index) v))
      index := index+1
    | .fbin .add m .f32 dst (.reg a) (.reg b) =>
      guard (m == {ftz := true : FMods})
      let v := Expr.mac .one (← env a.idx) (← env b.idx)
      env := upd env dst.idx (some v)
    | .bra .. | .ret => none
    | _ =>
      for (ty,r) in op.instr.dsts do
        if ty == B32 then env := upd env r none
  let some {instr := .ffma m .f32 _ (.reg _) (.reg v) (.reg _),guard := none, ..} := p[last]? | none
  guard (m == {rnd := some .rn, ftz := true : FMods} && index == 8)
  let sum ← env v.idx
  if sum == blockDot false 0 0 then return false
  guard (sum == blockDot true 0 0)
  return true

private def orders (src : String) : Option (Nat × Nat) := do
  let k ← (parseEntry src).toOption
  let p := k.prog.extract 0 k.origSize
  let pcs := ((List.range p.size).filter (fun i => p[i]?.any (fun op => op.instr matches .ffma ..))).toArray
  guard (pcs.size % 9 == 0)
  let blocks ← (List.range (pcs.size/9)).mapM fun b => blockOrder p (pcs.extract (9*b) (9*b+9))
  return (blocks.count false, blocks.count true)

-- Check the five full-mask shuffle offsets used in row.reduceLanes, including
-- the warp segment limit. Trace register operands back to integer literals.
private def shuffles (src : String) : Option (List Nat) := do
  let k ← (parseEntry src).toOption
  let p := k.prog.extract 0 k.origSize
  let mut imm : Nat → Option Int := fun _ => none
  let mut offsets := []
  for op in p do
    match op.instr with
    | .mov (.bits .w32) dst (.imm v) =>
      imm := upd imm dst.idx (if op.guard.isNone then some v else none)
    | .shfl .down _ _ _ (.reg step) (.reg limit) (.reg mask) =>
      guard (op.guard.isNone && imm limit.idx == some 31 && imm mask.idx == some (-1))
      let v ← imm step.idx
      guard (v > 0)
      offsets := v.toNat :: offsets
      for (ty,r) in op.instr.dsts do
        if ty == B32 then imm := upd imm r none
    | _ =>
      for (ty,r) in op.instr.dsts do
        if ty == B32 then imm := upd imm r none
  return offsets.reverse

private def gate := include_str "gate-whole.ptx"
private def grouped := include_str "verify-whole.ptx"
theorem compiled_decode_orders : orders gate = some (10,0) := by native_decide
theorem compiled_grouped_orders : orders grouped = some (12,26) := by native_decide

theorem decode_shuffle_offsets :
    shuffles gate = some ((List.replicate 6 [16,8,4,2,1]).flatten) := by native_decide
theorem grouped_shuffle_offsets :
    shuffles grouped = some ((List.replicate 38 [16,8,4,2,1]).flatten) := by native_decide

-- Replace the second link of the first ordered dot with a fresh zero.
private def broken := gate.replace "%f118, %f129, %f128;" "%f118, %f129, %f115;"
theorem reject_lost_addend : (parseEntry broken).isOk && (orders broken).isNone := by native_decide

end Server60.Whole
