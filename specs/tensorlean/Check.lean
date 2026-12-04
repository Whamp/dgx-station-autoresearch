import Frontend.Kernel
import PtxSem.Semantics.ThreadStep

/-! Finite, executable obligations on nvcc output using TensorLean's guarded PTX
thread step. No floating transcendental instruction occurs in these programs. -/
open PtxSem.Semantics

namespace Server60

private instance : Spec.Transcendental ℚ := ⟨id, id, id, id, 0⟩

private def initial : Thread ℚ :=
  { pc := 0, status := .running, regs := {
      pred := fun _ => false, b8 := fun _ => .int 0, b16 := fun _ => .int 0,
      b32 := fun _ => .int 0, b64 := fun _ => .int 0, b128 := fun _ => .int 0 } }

private def shared (g : Mem ℚ := .empty) : CTAShared ℚ :=
  { global := g, shared := .empty, mbar := fun _ => none }

private def execute (k : Frontend.Kernel) (launch : Launch ℚ) (tid : Nat)
    (fuel : Nat) (th : Thread ℚ) (mem : CTAShared ℚ) : Option (Thread ℚ × CTAShared ℚ) := do
  match th.status, fuel with
  | .exited, _ => return (th, mem)
  | .running, fuel + 1 =>
    let op ← k.prog[th.pc]?
    match execG launch tid op th mem with
    | .next th' mem' => execute k launch tid fuel th' mem'
    | _ => none
  | _, _ => none

private def reg (k : Frontend.Kernel) (ty : Ty) (name : String) : Option Nat := do
  let (actual, n) ← k.reg? name
  guard (actual == ty)
  return n

-- The slice starts after the routes == gridDim.y == 6 guard. Its two
-- live inputs are ctaid.x and ctaid.y. Test every CTA of the actual launch.
private def gateSpec (k : Frontend.Kernel) : Bool := (do
  let tile ← reg k B32 "%r1"
  let route ← reg k B32 "%r573"
  return (List.range (2304 / 4)).all fun x => (List.range 6).all fun y =>
    let th := (initial.setInt (w := .w32) ⟨tile⟩ x).setInt (w := .w32) ⟨route⟩ y
    match execute k { param := .empty } 0 20 th (shared) with
    | some (out, _) => out.regs.b32 route == Val.int (Int.ofNat ((y + x / 8) % 6))
    | none => false).getD false

-- At entry the first route is already divided by top_k. The other route
-- registers and count predicates are the live-ins set by the group loader.
private def verifySpec (k : Frontend.Kernel) : Bool := (do
  let count ← reg k B32 "%r12"
  let topK ← reg k B32 "%r88"
  let width ← reg k B32 "%r90"
  let first ← reg k B32 "%r26"
  let routes ← (List.range 5).mapM fun i => reg k B32 s!"%r{1501+i}"
  let guards ← (List.range 5).mapM fun i => reg k .pred s!"%p{8+i}"
  let outputs ← (List.range 6).mapM fun i => reg k B64 s!"%rd{86+i}"
  let start := (initial.setInt (w := .w32) ⟨width⟩ 5120).setInt (w := .w32) ⟨topK⟩ 6
  return ([5, 6] : List Nat).all fun rows =>
    (List.range rows).permutations.all fun order =>
      ((List.range (rows-1)).map (fun (v : Nat) => v + 2)).all fun used => (List.range 6).all fun phase =>
        let t := (start.setInt (w := .w32) ⟨count⟩ used).setInt (w := .w32) ⟨first⟩ order[0]!
        let t := (routes.zipIdx).foldl (fun (th : Thread ℚ) (r, i) =>
          th.setInt (w := .w32) ⟨r⟩ (Int.ofNat (6 * order[i+1]?.getD 0 + (phase+i)%6))) t
        let t := (guards.zipIdx).foldl (fun (th : Thread ℚ) (r, i) => th.set (τ := .pred) ⟨r⟩ (decide (used < i+2))) t
        match execute k {param := .empty} 0 64 t (shared) with
        | some (out, _) => outputs.zipIdx.all fun (r, i) =>
            out.regs.b64 r == Val.int (Int.ofNat (if i < used then order[i]! else 0))
        | none => false).getD false

-- Compute with rational values only on blocks without floating unary operations.
private def checks (text : String) (contract : Frontend.Kernel → Bool) (expected := true) : Bool :=
  match Frontend.parse text with
  | .ok k =>
    let supported := k.prog.all fun op => match op.instr with
      | .fun1 .. => false
      | _ => true
    supported && k.translated.isSome && (contract k == expected)
  | .error _ => false

-- Evaluate the compiled eight-element BF16 dot and scaled accumulation for
-- every entry of the emitted lookup table. The oracle decodes the original
-- ternary codebook directly. Distinct powers of four distinguish positions.
private def iq1DotSpec (k : Frontend.Kernel) : Bool := (do
  let weights ← (List.range 4).mapM fun i => reg k B32 s!"%r{114+i}"
  let acts ← (List.range 4).mapM fun i => reg k B32 s!"%r{109+i}"
  let scale ← reg k B32 "%f56"
  let multiplier ← reg k B32 "%f57"
  let accumulator ← reg k B32 "%f396"
  let t := (initial.setInt (w := .w32) ⟨scale⟩ 0x3fc00000).setInt (w := .w32) ⟨multiplier⟩ 0x40400000
  let t := t.setInt (w := .w32) ⟨accumulator⟩ 0xbf000000
  let base := acts.zipIdx.foldl (fun (th : Thread ℚ) (r, i) =>
    let lo := 0x3f80 + 2*i*0x100
    th.setInt (w := .w32) ⟨r⟩ (Int.ofNat (lo + 65536*(lo+0x100)))) t
  let entries := (include_str "iq1-table.txt").trimAscii.toString.splitOn "\n"
  guard (entries.length == 4096)
  return entries.zipIdx.all fun (line, idx) => (do
    let words ← (line.splitOn " ").mapM String.toNat?
    let grid :: pairs := words | none
    guard (pairs.length == 4)
    let th := (weights.zip pairs).foldl (fun (th : Thread ℚ) (r, word) =>
      th.setInt (w := .w32) ⟨r⟩ (Int.ofNat word)) base
    let (out, _) ← execute k {param := .empty} 0 48 th (shared)
    let value ← FP.elem .f32 false (out.regs.b32 accumulator)
    let offset : ℚ := if idx < 2048 then 1/8 else -1/8
    let dot ← (List.range 8).foldlM (init := (0 : ℚ)) fun acc i => do
      let digit : Nat := (grid / 2^(8*(i%4) + 4*(i/4))) % 16
      guard (digit < 3)
      return acc + 4^i*((digit : ℚ) - 1 + offset)
    return value.toReal? == some (9/2 * dot - 1/2)).getD false).getD false

theorem iq1s_table_and_dot : checks (include_str "iq1dot.ptx") iq1DotSpec = true := by native_decide

-- The aligned gate/up path has just shuffled a 16-bit code word and header
-- into each lane. Vary every 11-bit code at every 3-bit header position.
private def iq1CodeSpec (k : Frontend.Kernel) : Bool := (do
  let qs ← reg k B32 "%r122"
  let header ← reg k B32 "%r123"
  let byteShift ← reg k B32 "%r11"
  let headerShift ← reg k B32 "%r12"
  let result ← reg k B32 "%r128"
  return (List.range 4).all fun group => (List.range 2048).all fun code =>
    ([0, 1] : List Nat).all fun sign =>
      let shift := 3 * group
      let field := 7 * 2^shift
      let hi := (32767 - field) + (code / 256) * 2^shift + 32768 * sign
      let lo := code % 256
      let word := if group % 2 == 0 then lo + 256*(255-lo) else (255-lo) + 256*lo
      let t := (initial.setInt (w := .w32) ⟨qs⟩ word).setInt (w := .w32) ⟨header⟩ hi
      let t := (t.setInt (w := .w32) ⟨byteShift⟩ (8*(group%2))).setInt (w := .w32) ⟨headerShift⟩ shift
      match execute k {param := .empty} 0 8 t (shared) with
      | some (out, _) => out.regs.b32 result == Val.int (Int.ofNat code)
      | none => false).getD false

theorem iq1s_codebook_index : checks (include_str "iq1code.ptx") iq1CodeSpec = true := by native_decide
theorem iq1s_gate_route_permutation : checks (include_str "gate.ptx") gateSpec = true := by native_decide
theorem iq1s_verify_token_rows : checks (include_str "verify.ptx") verifySpec = true := by native_decide


-- One full PTX thread per case, from its parameter loads to its actual ret.
-- These five bases are disjoint even at the last row of token five.
private def bases : List Nat := [0x100000, 0x200000, 0x300000, 0x400000, 0x500000]

private def fp (n : Nat) : Val ℚ := .num .fp32 ((n : ℚ) : ExtReal ℚ)

private def reductionCase (k : Frontend.Kernel) (token row mask : Nat) (zero : Bool) : Bool := (do
  let ids := bases[0]!
  let weights := bases[1]!
  let partials := bases[2]!
  let scratch := bases[3]!
  let output := bases[4]! + 4 * (token * 5120 + row)
  let ptrs : List (Width × Val ℚ) := bases.map fun p => (.w64, .int p)
  let scalars : List (Width × Val ℚ) :=
    [(.w32, .int 6), (.w32, .int 5120), (.w32, .int 2304), (.w32, .int 384),
     (.w32, fp 2), (.w8, .int (if zero then 1 else 0))]
  let args := ptrs ++ scalars
  guard (args.length == k.params.length)
  let params := (k.params.zip args).foldl (fun (m : Mem ℚ) (p,w,v) => m.store (Frontend.Param.offset p) w v) .empty
  let launch : Launch ℚ := {
    param := params
    ntid := some ⟨128, 1, 1⟩
    ctaid := ⟨row / 128, token, 0⟩
    nctaid := ⟨40, 6, 1⟩ }
  let slots := List.range 6
  let global := slots.foldl (fun (m : Mem ℚ) s =>
    let route := token * 6 + s
    let id : ℤ := if mask.testBit s then (if s%2 == 0 then 0 else 383) else
      (if s%2 == 0 then 2^32-1 else 384)
    let m := m.store (ids+4*route) .w32 (.int id)
    let m := if row < 2304 then m.store (scratch+2*(route*2304+row)) .w16 (.int 123) else m
    -- Unselected weights and partials intentionally have no readable cells.
    if mask.testBit s then
      (m.store (weights+4*route) .w32 (fp (s+1))).store
        (partials+4*(route*5120+row)) .w32 (fp (7+s))
    else m) (if zero then Mem.empty else Mem.empty.store output .w32 (fp 11))
  let (_, out) ← execute k launch (row%128) 512 initial (shared global)
  let expected := slots.foldl (fun acc s =>
    if mask.testBit s then acc + 2*(s+1)*(7+s) else acc) (if zero then 0 else 11)
  let stored ← out.global.load output .w32
  let value ← FP.elem .f32 false stored
  guard (value.toReal? == some (expected : ℚ))
  -- Check the complete allocation footprint as well as the live scratch cells.
  guard (out.global.cells.size == global.cells.size + (if zero then 1 else 0))
  return row >= 2304 || slots.all fun s =>
    let addr := scratch+2*((token*6+s)*2304+row)
    out.global.load addr .w16 == some (Val.int (if mask.testBit s then 123 else 0))).getD false

private def reduceSpec (k : Frontend.Kernel) : Bool :=
  ([0,5] : List Nat).all fun token =>
    ([0,127,128,2303,2304,5119] : List Nat).all fun row =>
      (List.range 64).all fun mask => [false,true].all fun zero =>
        reductionCase k token row mask zero

theorem routed_reduction : checks (include_str "reduce.ptx") reduceSpec = true := by native_decide

-- Each mutation must still translate and must fail its original contract.
theorem reject_rotating_at_wrong_tile : checks
    ((include_str "gate.ptx").replace "%r84, %r1, 3;" "%r84, %r1, 2;") gateSpec false = true := by native_decide

theorem reject_lost_token_bit : checks
    ((include_str "verify.ptx").replace "%r119, %r118, 240;" "%r119, %r118, 224;") verifySpec false = true := by native_decide

theorem reject_dropped_dot_term : checks
    ((include_str "iq1dot.ptx").replace "%f74, %f11, %f73, %f72;" "%f74, %f11, %f73, %f70;") iq1DotSpec false = true := by native_decide

theorem reject_truncated_code : checks
    ((include_str "iq1code.ptx").replace "%r127, %r125, 8, 3;" "%r127, %r125, 8, 2;") iq1CodeSpec false = true := by native_decide

theorem reject_wrong_reduction_store : checks
    ((include_str "reduce.ptx").replace "[%rd8], %f41;" "[%rd8], %f18;") reduceSpec false = true := by native_decide

end Server60
