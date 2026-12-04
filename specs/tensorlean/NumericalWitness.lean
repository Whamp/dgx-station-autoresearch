import WholeKernel
import Reconstruct.Numerics.FloatSemantics

open PtxSem.Semantics PtxSem.Symbolic ErrorBound
namespace Server60.Whole.Witness

-- Only ex2 at positive infinity is reached on the hardware witness. Reject
-- every finite approximation before evaluation. The dummy finite functions
-- cannot affect that special case. The ideal run uses Whole.idealStep.
private instance : Spec.Transcendental ℚ := ⟨fun _ => 1, fun _ => 1, id, id, 0⟩
private def unspecified : Unspecified ℚ := ⟨fun _ _ _ _ => 0, fun _ _ _ _ => 0,
  fun _ _ _ => 0, fun _ _ _ => 0, fun _ _ _ => 0⟩

private def isNegInfZero (t : Thread ℚ) (a b : Operand B32) : Bool :=
  FP.elem .f32 false (t.eval a) == some ⊥ &&
    FP.elem .f32 false (t.eval b) == some ((0 : ℚ) : ExtReal ℚ)

-- Use TensorLean's hardware operators for every executed scalar floating
-- arithmetic operation and floating conversion. At -inf * 0 the upstream
-- operation has no numerical value. The device replay reads the actual NaN.
private def hardwareStep : LaneStep := fun l tid op t sh => do
  if op.guard.any (fun g => !g.holds t.regs) then return .next t.next sh
  let write {w : Width} (r : Reg (.bits w)) (v : Option (Val ℚ)) : Except String (Outcome ℚ) := do
    let some val := v | throw s!"unsupported hardware result at PC {t.pc}"
    return .next (t.set r val).next sh
  match op.instr with
  | .ffma m .f32 dst a b c =>
    write dst ((Fn3.ffma m .f32).hwEvalWithInf (t.eval a) (t.eval b) (t.eval c))
  | .fbin f m .f32 dst a b =>
    unless f.fixed m do throw "unexpected approximate binary instruction"
    let v := (Fn2.fbin f m .f32).hwEvalWithInf unspecified (fun _ => none) sh.global (t.eval a) (t.eval b)
    if v.isNone && f == .mul && isNegInfZero t a b then throw "witness: negative infinity times zero"
    write dst v
  | .fun1 f m .f32 dst a =>
    unless f.fixed m || (f == .ex2 && (FP.elem .f32 false (t.eval a) == some ⊤ ||
        isPosInf .fp32 (t.eval a))) do throw "unexpected finite approximation"
    write dst ((Fn1.fun1 f m .f32).hwEvalWithInf unspecified sh.global (t.eval a))
  | .cvt r m (.flt dt) st dw sw dst a =>
    write dst ((Fn1.cvtData r m (.flt dt) st dw sw).hwEvalWithInf unspecified sh.global (t.eval a))
  | .fsetp _ _ ftz ty _ _ a b =>
    for v in [t.eval a,t.eval b] do
      let some x := FP.elem ty false v | throw "invalid comparison"
      unless !ftz || FP.flushIn ty {ftz := true} x == x do throw "subnormal comparison"
    return execG l tid op t sh
  | .cvt _ _ (.int ..) (.int ..) .. | .ld .. | .ldv .. | .st .. | .stv ..
  | .pack .. | .cvtaToGlobal .. | .mov .. | .movSReg .. | .ibin .. | .iun .. | .shl .. | .shr .. | .mulWide ..
  | .bfi .. | .prmt .. | .selp .. | .setp .. | .pbin .. | .pnot .. | .bra .. | .ret
  | .shfl .. => return execG l tid op t sh
  | _ => throw s!"unhandled instruction at PC {t.pc}"

-- Trace warp zero in CTA (0,0,0), the first output row of a real-sized launch.
-- Gate and up have equal contents in separate allocations. Initialize the cells
-- this CTA can read. The device runner initializes and checks the full grid.
private def oneWarp (k : Frontend.Kernel) (step : LaneStep) : Except String Bool := do
  let grouped := k.name.contains "grouped_expert"
  let batch := if grouped then 6 else 1
  let width := 5120; let rows := 2304; let routes := 6 * batch
  let input := 0x100000; let experts := 0x200000; let plan := 0x300000
  let out := 0x400000; let gate : Nat := 0x1000000; let up : Nat := 0x2000000
  let args : List Nat := if grouped then
    [input,experts,plan,out,routes,6,rows,width,0x41200000,0]
    else [input,plan,experts,out,routes,6,width,rows,384,0x41200000]
  unless args.length == k.params.length do throw "ABI changed"
  let mut params : Mem ℚ := .empty
  for (p,x) in k.params.zip args do
    let w ← match p.size with
      | 1 => pure Width.w8 | 4 => pure Width.w32 | 8 => pure Width.w64
      | _ => throw "unexpected parameter width"
    params := params.store p.offset w (.int x)
  let mut m := k.initGlobal (.empty : Mem ℚ)
  m := ((m.store experts .w64 (.int gate)).store (experts+16) .w64 (.int up)).store (experts+36) .w32 (.int 1)
  if grouped then
    m := m.store plan .w32 (.int 6)
    for i in [:batch] do m := m.store (plan+4*(1+i)) .w32 (.int (6*i))
    for (x,i) in ([0,0,batch] : List Nat).zipIdx do m := m.store (plan+4*(1+routes+i)) .w32 (.int x)
  else m := m.store plan .w32 (.int 0)
  for token in [:batch] do
    for pair in [:width/2] do
      let v : Nat := if pair == 0 then 0x7f00 else if pair == 128 then 0xff00 else 0
      m := m.store (input+2*token*width+4*pair) .w32 (.int v)
  for block in [:width/256] do
    for word in [:25] do
      for matrix in [gate, up] do
        m := m.store (matrix+50*block+2*word) .w16 (.int (if word == 0 then 0x4400 else 0))
  let l : Launch ℚ := {
    param := params, paramBytes := k.paramBytes, ntid := some ⟨128,1,1⟩
    ctaid := ⟨0,0,0⟩, nctaid := ⟨576,routes,1⟩}
  unless l.paramBytes < Frontend.globalBase && l.sharedWindow + l.sharedExtent ≤ Frontend.globalBase do
    throw "overlapping address windows"
  let sh ← runInitialWarp step k l 0 {global := m, shared := .empty, mbar := fun _ => none}
  return (List.range batch).all fun t =>
    ((sh.global.load (out+2*(6*t*rows)) .w16).bind (FP.elem .bf16 false)) == some ((0 : ℚ) : ExtReal ℚ)

def check (src : String) : Except String Unit := do
  let k ← parseEntry src
  unless ← oneWarp k idealStep do throw "ideal output is missing or nonzero"
  match oneWarp k hardwareStep with
  | .error "witness: negative infinity times zero" => return ()
  | .error e => throw e
  | .ok _ => throw "hardware evaluation did not reach an invalid product"

-- Decode the witness from the same source formats as the production kernel.
theorem finite_witness_fields :
    FP.ofBits (𝕜 := ℚ) .bf16 0x7f00 = some ↑((2 : ℚ)^127) ∧
    FP.ofBits (𝕜 := ℚ) .bf16 0xff00 = some ↑(-((2 : ℚ)^127)) ∧
    FP.ofBits (𝕜 := ℚ) .fp16 0x4400 = some ↑(4 : ℚ) ∧
    FP.ofBits (𝕜 := ℚ) .bf16 0xbf60 = some ↑(-7/8 : ℚ) := by native_decide

private def fp (x : ℚ) : Val ℚ := .num .fp32 ↑x
private def accumulate := Fn3.ffma {rnd := some .rn, ftz := true} .f32

-- The inner eight-term dot is perfectly representable. The outer scaled FMA
-- overflows. An opposite contribution at the next block then adds to -inf.
theorem scaled_fma_overflow :
    let dot : ℚ := (-7/8)*(2^127)
    let inf : Val ℚ := .num .fp32 ⊥
    accumulate.hwEvalWithInf (fp 4) (fp dot) (fp 0) = some inf ∧
    accumulate.hwEvalWithInf (fp 4) (fp (-dot)) inf = some inf := by native_decide

-- With the raw tensor inputs decoded exactly the projection is zero, for
-- any equal coefficient at these positions. This is independent of summation.
theorem reference_dot (w a : ℝ) : a*w + (-a)*w = 0 := by ring

end Server60.Whole.Witness
