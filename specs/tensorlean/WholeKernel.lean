import Frontend.Kernel
import PtxSem.Semantics.WarpStep

open PtxSem.Semantics
namespace Server60.Whole

-- TensorLean's global and generic lookups use the same cell throughout the
-- LUT when its address lies above the parameter and shared-memory windows.
theorem global_table_address {K : Type} (l : Launch K) (tid offset bytes : Nat)
    (hp : l.paramBytes < Frontend.globalBase)
    (hs : l.sharedWindow + l.sharedExtent ≤ Frontend.globalBase) :
    let addr := Frontend.globalBase + offset
    l.spaceAt .generic addr bytes = .global ∧
    l.inSharedWindow addr bytes = false ∧ l.placeOf tid .generic addr bytes = some addr := by
  dsimp only
  have hparam : ¬ Frontend.globalBase + offset + bytes ≤ l.paramBytes := by omega
  have hshared : ¬ Frontend.globalBase + offset < l.sharedWindow + l.sharedExtent := by omega
  simp [Launch.spaceAt, Launch.inSharedWindow, Launch.placeOf, hparam, hshared]

-- The only extra spelling accepted is the conversion immediately following
-- mov.u64 reg, iq1_dot_lut. TensorLean assigns that declared global its generic
-- address at load time. Require identical scopes and no intervening label.
def parseEntry (src : String) : Except String Frontend.Kernel := do
  let st ← Frontend.front src
  let [entry] := st.kernels.toList | throw "expected one CUDA entry"
  let some lut := st.globals.toList.find? (·.name == "iq1_dot_lut") | throw "missing IQ1 table"
  unless lut.addr == Frontend.globalBase && lut.init.length * lut.w.bytes == 65536 do
    throw "unexpected IQ1 global address or size"
  let mut items := entry.items
  for i in [:items.size] do
    if let some (.instr sc none "cvta.global.u64" [dst, .name srcReg] line) := items[i]? then
      let some (.instr prev none "mov.u64" [.name ptr, .name "iq1_dot_lut"] _) := items[i-1]?
        | throw s!"line {line}: expected direct global symbol"
      unless i > 0 && sc == prev && ptr == srcReg do throw "unproven global pointer"
      items := items.set! i (.instr sc none "mov.u64" [dst, .name srcReg] line)
  let k ← { entry with items }.kernel st.globalsOf
  let _ ← k.translatedE
  return k

-- Retain both outcomes of every data-dependent branch. At the two-instruction
-- lane test, a nonleader can only follow the taken edge. Verify that thread,
-- lane and predicate each have one definition and no branch jumps past it.
private def successors (p : Program) (cut : List Nat) (pc : Nat) : List Nat :=
  match p[pc]? with
  | none => []
  | some op => match op.instr with
    | .ret => if op.guard.isSome then [pc+1] else []
    | .bra target => if op.guard.isNone || cut.contains pc then [target] else [target,pc+1]
    | _ => [pc+1]

private def visit (p : Program) (cut : List Nat) (stop : Option Nat) (fuel : Nat)
    (todo : List Nat) (seen : Array Bool) : Array Bool :=
  match fuel, todo with
  | n+1, pc::rest =>
    if seen[pc]?.getD true then visit p cut stop n rest seen
    else
      let next := if stop == some pc then [] else successors p cut pc
      visit p cut stop n (next ++ rest) (seen.set! pc true)
  | _, _ => seen

private def reached (p : Program) (cuts : List Nat) (stop : Option Nat := none) : Array Bool :=
  visit p cuts stop (2*p.size+2) [0] (Array.replicate p.size false)

-- Certify non-reachability when execution stops at a candidate definition.
-- Recheck every outgoing edge to make the DFS budget irrelevant to soundness.
def dominates (p : Program) (definition use : Nat) : Bool :=
  let s := reached p [] (some definition)
  s[0]?.getD false && !(s[use]?.getD true) && (List.range p.size).all fun pc =>
    pc == definition || !(s[pc]?.getD false) || (successors p [] pc).all fun q => s[q]?.getD false

def singleDef (p : Program) (ty : Ty) (r : Nat) : Option Nat :=
  match (List.range p.size).filter (fun pc => p[pc]?.any (fun op => op.instr.dsts.contains (ty,r))) with
  | [i] => some i
  | _ => none

private def laneCuts (k : Frontend.Kernel) (grouped : Bool) : Option (List Nat) := do
  let p := k.prog.extract 0 k.origSize
  let (tidTy, tid) ← k.reg? (if grouped then "%r1" else "%r2")
  let (laneTy, lane) ← k.reg? (if grouped then "%r3" else "%r4")
  guard (tidTy == B32 && laneTy == B32)
  let a ← singleDef p B32 tid
  let b ← singleDef p B32 lane
  let {instr := .movSReg dest .tidX, guard := none, ..} ← p[a]? | none
  let {instr := .ibin .and ty dst (.reg src) (.imm mask), guard := none, ..} ← p[b]? | none
  guard (dest.idx == tid && dst.idx == lane && src.idx == tid && ty.width == .w32 && mask == 31)
  guard (dominates p a b)
  let mut cuts := []
  for i in [:p.size-1] do
    if let some {instr := .setp .ne ty pred (.reg src) (.imm z), guard := none, ..} := p[i]? then
      if ty.width == .w32 && src.idx == lane && z == 0 then
        let some {instr := .bra _, guard := some g, ..} := p[i+1]? | none
        guard (g.pred == pred && !g.neg && singleDef p .pred pred.idx == some i)
        guard (dominates p b i && dominates p i (i+1))
        cuts := (i+1)::cuts
  guard (!cuts.isEmpty)
  return cuts

private def isStore (p : Program) (pc : Nat) : Bool :=
  match p[pc]? with
  | some {instr := .st .., ..} | some {instr := .stv .., ..} => true
  | _ => false

-- Check the inductive invariant separately from graph exploration so the
-- proof remains valid even if the explorer stops too early.
private def closed (p : Program) (cuts : List Nat) (s : Array Bool) : Bool :=
  s[0]?.getD false && (List.range s.size).all fun x =>
    !(s[x]?.getD false) || (!isStore p x && (successors p cuts x).all fun y => s[y]?.getD false)

private theorem path_has_no_store {p : Program} {cuts : List Nat} {s : Array Bool}
    (h : closed p cuts s = true) {pc : Nat}
    (path : Relation.ReflTransGen (fun a b => b ∈ successors p cuts a) 0 pc) :
    isStore p pc = false := by
  simp only [closed, Bool.and_eq_true] at h
  obtain ⟨start, step⟩ := h
  have member (i : Nat) (hi : s[i]?.getD false = true) :
      isStore p i = false ∧ ∀ j ∈ successors p cuts i, s[j]?.getD false = true := by
    have lt : i < s.size := by
      by_contra! ge
      simp [Array.getElem?_eq_none ge] at hi
    have rule := List.all_eq_true.mp step i (List.mem_range.mpr lt)
    simpa [hi, List.all_eq_true] using rule
  have reachable : s[pc]?.getD false = true := by
    induction path with
    | refl => exact start
    | tail _ edge ih => exact (member _ ih).2 _ edge
  exact (member _ reachable).1

def storeCoverage (k : Frontend.Kernel) (grouped : Bool) : Bool :=
  match laneCuts k grouped with
  | none => false
  | some cuts =>
    let p := k.prog.extract 0 k.origSize
    (List.range p.size).any (isStore p) && closed p cuts (reached p cuts)

-- Recover the scalar expression feeding every BF16 store, with the two
-- registers that hold the gate and up dot products as free variables.
private inductive Scalar where
  | input (reg : Nat)
  | bits (val : Int)
  | bin (op : FBin) (a b : Scalar)
  | unary (op : FUn) (a : Scalar)
  deriving BEq

private def operand (env : Nat → Scalar) : Operand B32 → Option Scalar
  | .reg r => some (env r.idx)
  | .imm v => some (.bits v)
  | _ => none

private def sigmoidExpr (g u : Scalar) : Scalar :=
  .bin .mul u (.bin .mul g (.unary .rcp (.bin .add
    (.unary .ex2 (.bin .mul g (.bits 0xbfb8aa3b))) (.bits 0x3f800000))))

-- Read exactly the six float instructions preceding the BF16 conversion.
-- Reject jumps into the expression, predication, saturation and redefinitions
-- of the stored halfword on any path.
private def storeExpr (p : Program) (pc : Nat) : Option Bool := do
  let some {instr := .st .global ty .w16 _ (.reg val), guard := none, ..} := p[pc]? | none
  guard (ty.width == .w16)
  let i ← singleDef p (.bits .w16) val.idx
  let some {instr := .cvt none mode (.flt .bf16) (.flt .f32) .w16 .w32 _ (.reg src),
            guard := none, ..} := p[i]? | none
  guard (i ≥ 6 && mode == {rnd := some .rn : FMods} && dominates p i pc)
  let start := i-6
  guard (p.all fun op => match op.instr with
    | .bra target => !(start < target && target ≤ i)
    | _ => true)
  let mut env : Nat → Scalar := Scalar.input
  for pos in [start:i] do
    let some op := p[pos]? | none
    guard op.guard.isNone
    match op.instr with
    | .fbin f m .f32 dst a b =>
      guard (m == {ftz := true : FMods})
      env := upd env dst.idx (.bin f (← operand env a) (← operand env b))
    | .fun1 f m .f32 dst a =>
      let expected : FMods := if f == .ex2 then {ftz := true, approx := true} else {ftz := true, rnd := some .rn}
      guard (m == expected)
      env := upd env dst.idx (.unary f (← operand env a))
    | _ => none
  let expr := env src.idx
  let .bin .mul (.input u) (.bin .mul (.input g) _) := expr | none
  return u != g && expr == sigmoidExpr (.input g) (.input u)

def allStoreExpressions (source : String) : Bool := (parseEntry source).toOption.any fun k =>
  let p := k.prog.extract 0 k.origSize
  let stores := (List.range p.size).filter (isStore p)
  !stores.isEmpty && stores.all fun pc => (storeExpr p pc).getD false

-- Evaluate the checked expression using TensorLean's ideal FP operators for
-- arbitrary finite real gate/up inputs. This includes nonintegral exponents.
private noncomputable def Scalar.eval (regs : Nat → ℝ) (literal : Int → Option (ExtReal ℝ)) :
    Scalar → Option (ExtReal ℝ)
  | .input i => some ((regs i : ℝ) : ExtReal ℝ)
  | .bits b => literal b
  | .bin op l r => do FP.bin op (← l.eval regs literal) (← r.eval regs literal)
  | .unary op x => do FP.un op (← x.eval regs literal)

theorem sigmoid_ops_all_real (regs : Nat → ℝ) (gateReg upReg : Nat)
    (literal : Int → Option (ExtReal ℝ)) (c : ℝ)
    (hc : literal 0xbfb8aa3b = some (c : ExtReal ℝ))
    (hone : literal 0x3f800000 = some ((1 : ℝ) : ExtReal ℝ)) :
    (sigmoidExpr (.input gateReg) (.input upReg)).eval regs literal =
      some (((regs upReg) * ((regs gateReg) /
        (Real.exp ((regs gateReg)*c*Real.log 2) + 1)) : ℝ) : ExtReal ℝ) := by
  have h : Real.exp (regs gateReg*c*Real.log 2) + 1 ≠ 0 := by positivity
  have reciprocal (v : ℝ) (hv : v ≠ 0) : FP.un .rcp (v : ExtReal ℝ) = some ((v⁻¹ : ℝ) : ExtReal ℝ) := by
    change (if v = 0 then none else _) = _
    simp only [hv, ↓reduceIte]
  have ex2 (v : ℝ) : FP.un .ex2 (v : ExtReal ℝ) = some ((Real.exp (v * Real.log 2) : ℝ) : ExtReal ℝ) := rfl
  have mul (a b : ℝ) : FP.bin .mul (a : ExtReal ℝ) (b : ExtReal ℝ) = some ((a*b : ℝ) : ExtReal ℝ) := rfl
  have add (a b : ℝ) : FP.bin .add (a : ExtReal ℝ) (b : ExtReal ℝ) = some ((a+b : ℝ) : ExtReal ℝ) := rfl
  simp only [sigmoidExpr, Scalar.eval, hc, hone, mul, add, ex2, reciprocal _ h, bind, Option.bind, div_eq_mul_inv]

-- On integral arguments 2^x is rational. Only the combined exp(x*log(2))
-- operation is used, and the runner checks its argument before every call.
private instance : Spec.Transcendental ℚ := ⟨fun x => (2 : ℚ)^x.floor, fun _ => 1, id, id, 0⟩

theorem integral_ex2 (n : ℤ) : Real.exp ((n : ℝ) * Real.log 2) = ((2 : ℚ)^n : ℚ) := by
  rw [← Real.log_zpow, Real.exp_log (by positivity)]
  simp [Rat.cast_zpow]

private def exactDomain (op : Instr) (th : Thread ℚ) : Bool :=
  match op with
  | .fun1 .ex2 _ .f32 _ a => ((FP.elem .f32 false (th.eval a)).bind ExtReal.toReal?).any
      fun x => x.den == 1 && x.num.natAbs ≤ 13000000
  | .fun1 .rcp .. | .fun1 .neg .. | .fun1 .abs .. => true
  | .fun1 .. => false
  | _ => true

private def initThread : Thread ℚ :=
  {pc := 0, status := .running, regs := {
    pred := fun _ => false, b8 := fun _ => .int 0, b16 := fun _ => .int 0,
    b32 := fun _ => .int 0, b64 := fun _ => .int 0, b128 := fun _ => .int 0 } }

abbrev LaneStep := Launch ℚ → Nat → GInstr → Thread ℚ → CTAShared ℚ → Except String (Outcome ℚ)

def idealStep : LaneStep := fun l tid op t sh => do
  unless exactDomain op.instr t do throw s!"nonintegral or unsupported elementary function at {t.pc}"
  return execG l tid op t sh

-- Run a lane until it exits or blocks at its next warp instruction.
private def runLane (step : LaneStep) (k : Frontend.Kernel) (l : Launch ℚ) (tid fuel : Nat) (t : Thread ℚ)
    (sh : CTAShared ℚ) : Except String (Thread ℚ × CTAShared ℚ) := do
  match fuel with
  | 0 => throw "lane step budget"
  | fuel+1 =>
    if t.status == .exited then return (t, sh)
    let some op := k.prog[t.pc]? | throw "PC outside kernel"
    match ← step l tid op t sh with
    | .next next mem => runLane step k l tid fuel next mem
    | .block => return (t, sh)
    | .wrong e => throw s!"lane {tid}, PC {t.pc}, PTX line {k.ptxLine[t.pc]!}: {e}"

-- The programs have only full-mask shuffles. Every lane runs to its next
-- wait; use TensorLean's mask grouping and warp transition to release it.
private def runWarp (step : LaneStep) (k : Frontend.Kernel) (l : Launch ℚ) (base fuel : Nat)
    (threads : Array (Thread ℚ)) (sh : CTAShared ℚ) : Except String (CTAShared ℚ) := do
  match fuel with
  | 0 => throw "warp step budget"
  | fuel+1 =>
    let mut ts := threads
    let mut mem := sh
    for i in [:32] do
      let (t, m) ← runLane step k l (base+i) 4000 (ts[i]?.getD initThread) mem
      ts := ts.set! i t
      mem := m
    if ts.all (fun t => t.status == .exited) then return mem
    let some i := ts.findIdx? (fun t => t.status == .running) | throw "no runnable lanes"
    let lanes (n : Nat) : LaneState ℚ := Id.run do
      if n < base || n ≥ base+32 then return .absent
      let t := ts[n-base]?.getD initThread
      if t.status == .exited then return .exited
      let some op := k.prog[t.pc]? | return .absent
      return .waiting ⟨t, op.instr, t.pc⟩
    let some ws ← group lanes (base+i) | throw "warp deadlock"
    unless ws.all (fun (_,w) => w.instr matches .shfl ..) do throw "unexpected collective"
    let (advanced, nextMem) ← execWarp l ws mem
    for (n, t) in advanced do ts := ts.set! (n-base) t.next
    runWarp step k l base fuel ts nextMem

def runInitialWarp (step : LaneStep) (k : Frontend.Kernel) (l : Launch ℚ) (warp : Nat)
    (sh : CTAShared ℚ) : Except String (CTAShared ℚ) :=
  runWarp step k l (warp*32) 4000 (Array.replicate 32 initThread) sh

private def input := 0x100000
private def experts := 0x200000
private def plan := 0x300000
private def output := 0x400000
private def gate := 0x1000000
private def up := 0x2000000

private def put (m : Mem ℚ) (a : Nat) (w : Width) (v : Nat) :=
  m.store a w (.int v)

def fixture (k : Frontend.Kernel) (grouped : Bool) (width batch : Nat) (resident : Bool) (warps : List Nat) (clamped := false) :
    Except String Unit := do
  let rows := 2304
  let tile := rows/4 - 1
  let firstRow := 4*tile
  let tokens := if grouped then batch else 1
  let routes := 6*tokens
  let slots := if grouped then (([5,0,4,1,3,2] : List Nat).filter (· < batch)).zipIdx.map
      (fun (token,i) => 6*token+i) else [(tile/8)%6]
  let limitBits := if clamped then 0x41200000 else 0 -- model limit 10.0
  let args := if grouped then
      [input, experts, plan, output, routes, 6, rows, width, limitBits, 0]
    else [input, plan, experts, output, 6, 6, width, rows, 384, limitBits]
  unless k.params.length == args.length do throw "kernel ABI changed"
  let mut params : Mem ℚ := .empty
  for (p, a) in k.params.zip args do
    let w ← match p.size with
      | 1 => pure Width.w8 | 4 => pure Width.w32 | 8 => pure Width.w64
      | _ => throw "unexpected parameter width"
    params := put params p.offset w a
  let mut m := k.initGlobal (.empty : Mem ℚ)
  m := put (put (put m experts .w64 gate) (experts+16) .w64 up) (experts+36) .w32 resident.toNat
  if grouped then
    m := put m plan .w32 1
    for (slot, i) in slots.zipIdx do m := put m (plan+4*(1+i)) .w32 slot
    for (x, i) in ([0,0,batch] : List Nat).zipIdx do m := put m (plan+4*(1+routes+i)) .w32 x
  else m := put m (plan+4*slots[0]!) .w32 0
  -- Only the final quant block has a nonzero activation. The active lane
  -- varies by token. Up weights differ by lane parity and projection row.
  for token in [:tokens] do
    for j in [:width/2] do
      let v := if j == (width-256)/2 + token*4 then (if clamped then 0xc680 else 0x4680) else 0
      m := put m (input+2*token*width+4*j) .w32 v
  for r in [:4] do
    let row := firstRow+r
    for b in [:width/256] do
      let off := 50*(row*(width/256)+b)
      m := put m (gate+off) .w16 0x6c00
      m := put m (up+off) .w16 (0x1000 + r*0x400)
      for j in [:16] do
        m := put m (gate+off+2+2*j) .w16 0x0202
        m := put m (up+off+2+2*j) .w16 0x0002
      for j in [:8] do
        m := put m (gate+off+34+2*j) .w16 0
        m := put m (up+off+34+2*j) .w16 0x8000
  let l : Launch ℚ := {param := params, paramBytes := k.paramBytes, ntid := some ⟨128,1,1⟩, ctaid := ⟨tile,0,0⟩, nctaid := ⟨rows/4,if grouped then 1 else 6,1⟩}
  unless l.paramBytes < Frontend.globalBase && l.sharedWindow + l.sharedExtent ≤ Frontend.globalBase do
    throw "IQ1 global overlaps another address window"
  let mut sh : CTAShared ℚ := {global := m, shared := .empty, mbar := fun _ => none}
  for warp in warps do
    sh ← runInitialWarp idealStep k l warp sh
  unless sh.global.cells.size == m.cells.size + slots.length*warps.length do throw "wrong output footprint"
  let gateSum : ℚ := if clamped then -(2^23) else 2^23
  let exponent : ℤ := if clamped then 12102203 else -12102203
  let sigmoidGate := gateSum / (1 + (2 : ℚ)^exponent)
  for slot in slots do
    for r in warps do
      let row := firstRow+r
      let a := output+2*(slot*rows+row)
      let some v := sh.global.load a .w16 | throw s!"missing output for slot {slot}, row {row}"
      let magnitude : ℚ := 2^r * (if (slot/6)%2 == 0 then 1 else 9)
      let expectedUp := if clamped then min magnitude 10 else -magnitude
      let actual := (FP.elem .bf16 false v).bind ExtReal.toReal?
      unless actual == some (sigmoidGate*expectedUp) do throw s!"wrong output at slot {slot}, row {row}"

-- This proposition quantifies over paths of arbitrary length in the actual
-- entry graph, including loops and every choice at non-lane branches.
def StorePathsGuarded (k : Frontend.Kernel) : Prop :=
  ∃ cuts, laneCuts k (k.name.contains "grouped_expert") = some cuts ∧
    ∀ pc, Relation.ReflTransGen
      (fun a b => b ∈ successors (k.prog.extract 0 k.origSize) cuts a) 0 pc →
      isStore (k.prog.extract 0 k.origSize) pc = false

def checkedOwnership (source : String) : Bool := (parseEntry source).toOption.any fun k =>
  storeCoverage k (k.name.contains "grouped_expert")

theorem certifiedOwnership {source : String} (h : checkedOwnership source = true) :
    ∃ k, parseEntry source = .ok k ∧ StorePathsGuarded k := by
  unfold checkedOwnership at h
  cases hp : parseEntry source with
  | error e => rw [hp] at h; contradiction
  | ok k =>
    refine ⟨k, rfl, ?_⟩
    rw [hp] at h
    change storeCoverage k _ = true at h
    unfold storeCoverage at h
    cases hc : laneCuts k (k.name.contains "grouped_expert") with
    | none => simp [hc] at h
    | some cuts =>
      refine ⟨cuts, hc, fun _ path => path_has_no_store (p := k.prog.extract 0 k.origSize) (s := reached (k.prog.extract 0 k.origSize) cuts) ?_ path⟩
      simp only [hc, Bool.and_eq_true] at h
      exact h.2

def main (args : List String) : IO Unit := do
  let clamped := args.getLast? == some "clamp"
  let [file, widthText, batchText, residency, warpText] := if clamped then args.dropLast else args
    | throw (IO.userError "expected entry.ptx width batch resident|mapped all|warp [clamp]")
  let src ← IO.FS.readFile file
  let k ← IO.ofExcept (parseEntry src)
  let grouped := k.name.contains "grouped_expert"
  let some width := widthText.toNat? | throw (IO.userError "invalid width")
  let some batch := batchText.toNat? | throw (IO.userError "invalid batch")
  let warps ← match warpText.toNat?, warpText with
    | _, "all" => pure (List.range 4)
    | some i, _ => if i < 4 then pure [i] else throw (IO.userError "invalid warp")
    | _, _ => throw (IO.userError "invalid warp")
  unless [256,5120].contains width && batch ≥ 1 && batch ≤ 6 &&
         (grouped || batch == 1) && ["resident","mapped"].contains residency do
    throw (IO.userError "unsupported fixture")
  IO.println s!"{k.name}: {k.origSize} instructions, width {width}, batch {batch}, {residency}, warps {warps}, clamp={clamped}"
  (← IO.getStdout).flush
  IO.ofExcept (fixture k grouped width batch (residency == "resident") warps clamped)
  IO.println "all selected threads returned and produced the expected output cells"

end Server60.Whole

def main := Server60.Whole.main
