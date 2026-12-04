import BoundedDot

open PtxSem.Semantics ErrorBound
namespace Server60.Bounds

-- Every finite FP16 header scale times each of the eight odd multipliers is
-- an exact, FTZ-stable FP32. Include FP16 subnormals and both signed zeros.
private def exactScale (bits : Nat) : Bool := Id.run do
  if bits/1024%32 == 31 then return true
  let some d := (FP.ofBits (𝕜 := ℚ) .fp16 bits).bind ExtReal.toReal? | return false
  let f : FMods := {ftz := true}
  return FP.flushIn .f32 f (d : ExtReal ℚ) == (d : ExtReal ℚ) && (List.range 8).all fun i =>
    let s := d * (2*(i : ℚ)+1)
    decide (|s| ≤ 982560) && hwFit .f32 f (s : ExtReal ℚ) == some (s : ExtReal ℚ) &&
      FP.flushIn .f32 f (s : ExtReal ℚ) == (s : ExtReal ℚ)

theorem iq1_finite_scales_exact (bits : Fin 65536) : exactScale bits.val = true := by
  have h : (List.range 65536).all exactScale = true := by native_decide
  exact List.all_eq_true.mp h _ (List.mem_range.mpr bits.isLt)

-- Independently decode the original ternary digits and both offset signs.
-- Check every emitted BF16 operand against that rational value.
private def tableExact : Bool := Id.run do
  let rows := (include_str "iq1-table.txt").trimAscii.toString.splitOn "\n"
  if rows.length != 4096 then return false
  return rows.zipIdx.all fun (line, i) => (do
    let code :: pairs ← (line.splitOn " ").mapM String.toNat? | none
    guard (pairs.length == 4)
    return (List.range 8).all fun j => (do
      let pair ← pairs[j/2]?
      let bits := (pair / 2^(16*(j%2))) % 65536
      let q := ((code / 2^(8*(j%4)+4*(j/4)) % 16 : Nat) : ℚ) - 1 +
        (if i < 2048 then (1/8 : ℚ) else -1/8)
      return FP.ofBits (𝕜 := ℚ) .bf16 bits == some (q : ExtReal ℚ) && decide (|q| ≤ 9/8) &&
        FP.flushIn .f32 {ftz := true} (q : ExtReal ℚ) == (q : ExtReal ℚ)).getD false).getD false

theorem emitted_iq1_table_exact : tableExact = true := by native_decide

end Server60.Bounds
