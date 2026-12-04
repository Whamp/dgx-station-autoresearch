import BoundedDot

namespace Server60.Bounds

private def partialDot (block lane : Nat) (js : List Nat) : Expr :=
  js.foldl (fun acc j =>
    let i := 256*block + 8*lane + j
    .mac (.quant i) (.input i) acc) .zero

def blockDot (split : Bool) (block lane : Nat) : Expr :=
  if split then
    .mac .one (partialDot block lane [0,2,4,6]) (partialDot block lane [1,3,5,7])
  else partialDot block lane (List.range 8)

private def laneSum (split : Bool) (lane : Nat) : Expr :=
  (List.range 20).foldl (fun acc block =>
    .mac (.scale (32*block+lane)) (blockDot split block lane) acc) .zero

-- Unroll lane zero's shuffle dependencies. From the first to the last stage
-- the peer offsets are 16, 8, 4, 2, 1.
private def reduceLanes (split : Bool) : Nat → Nat → Expr
  | 0, i => laneSum split i
  | n+1, i => .mac .one (reduceLanes split n i) (reduceLanes split n (i + 32/2^(n+1)))

def row (split : Bool) := reduceLanes split 5 0

private abbrev Term := Nat × List Coeff
private def terms : Expr → List Coeff → List Term
  | .zero, _ => []
  | .input i, factors => [(i,factors)]
  | .mac a l r, factors => terms l (if a == .one then factors else a::factors) ++ terms r factors

private def sortedTerms (e : Expr) :=
  (terms e []).mergeSort (fun a b => a.1 ≤ b.1)

private def referenceTerms : List Term :=
  (List.range 5120).map fun i => (i,[.quant i,.scale (i/8)])

private noncomputable def value (x : Nat → ℝ) (c : Coeff → ℝ) (t : Term) :=
  x t.1 * (t.2.map c).prod

private theorem expand (e : Expr) (x : Nat → ℝ) (c : Coeff → ℝ) (one : c .one = 1)
    (fs : List Coeff) : ((terms e fs).map (value x c)).sum = e.exact x c * (fs.map c).prod := by
  induction e generalizing fs with
  | zero => simp [terms,Expr.exact]
  | input i => simp [terms,Expr.exact,value]
  | mac a l r il ir =>
    by_cases h : a = .one
    · subst a; simp [terms,il,ir,Expr.exact,one,add_mul]
    · simp [terms,h,il,ir,Expr.exact]; ring

theorem iq1_schedule (split : Bool) :
    (row split).checked = true ∧ (row split).depth = (if split then 30 else 33) ∧
    (row split).cap ≤ 2^50 ∧ sortedTerms (row split) = referenceTerms := by
  cases split <;> native_decide

noncomputable def referenceDot (x : Nat → ℝ) (c : Coeff → ℝ) : ℝ :=
  (referenceTerms.map (value x c)).sum

theorem row_exact (split : Bool) (x : Nat → ℝ) (c : Coeff → ℝ) (one : c .one = 1) :
    (row split).exact x c = referenceDot x c := by
  have h := (iq1_schedule split).2.2.2
  unfold referenceDot
  rw [← h]
  have p : (sortedTerms (row split)).Perm (terms (row split) []) := List.mergeSort_perm ..
  rw [(p.map (value x c)).sum_eq]
  simpa using (expand (row split) x c one []).symm

-- Remove the underflow allowance from the data-dependent mass to express the
-- final result using only the ordinary sum of absolute GGUF products.
private theorem mass_upper (e : Expr) (x : Nat → ℝ) (c : Coeff → ℝ) (hc : ∀ a, |c a| ≤ a.cap) :
    e.mass x c ≤ e.exact (fun i => |x i|) (fun a => |c a|) + e.cap*pad := by
  induction e with
  | zero => simp [Expr.mass,Expr.exact,Expr.cap]
  | input i => simp [Expr.mass,Expr.exact,Expr.cap]
  | mac a l r il ir =>
    simp only [Expr.mass,Expr.exact,Expr.cap,Nat.cast_add,Nat.cast_mul,Nat.cast_ofNat]
    have lerr := mul_le_mul_of_nonneg_left il (abs_nonneg (c a))
    have widen := mul_le_mul_of_nonneg_right (hc a)
      (show 0 ≤ (l.cap : ℝ)*pad+pad by positivity)
    nlinarith only [lerr,ir,widen]

noncomputable def absDot (x : Nat → ℝ) (c : Coeff → ℝ) : ℝ :=
  referenceDot (fun i => |x i|) (fun a => |c a|)

theorem reference_abs_le (x : Nat → ℝ) (c : Coeff → ℝ) (one : c .one = 1) :
    |referenceDot x c| ≤ absDot x c := by
  have triangle (e : Expr) : |e.exact x c| ≤ e.exact (fun i => |x i|) (fun a => |c a|) := by
    induction e with
    | zero => simp [Expr.exact]
    | input i => exact le_rfl
    | mac a l r il ir =>
      simp only [Expr.exact]
      exact (abs_add_le _ _).trans (add_le_add
        (by rw [abs_mul]; exact mul_le_mul_of_nonneg_left il (abs_nonneg _)) ir)
  unfold absDot
  rw [← row_exact false x c one, ← row_exact false _ _ (by simp [one])]
  exact triangle _

-- Any bounded BF16 coordinates, including zeros and subnormals. The left
-- side uses the ordered or split FP32 dot, then the twenty block FMAs and
-- five warp adds. No lower bound on the exact dot is required.
theorem projection_bound (split : Bool) (x : Nat → ℝ) (c : Coeff → ℝ)
    (hx : ∀ i, |x i| ≤ 192) (hc : ∀ a, |c a| ≤ a.cap) (one : c .one = 1) :
    (row split).FiniteOps x c ∧
    |(row split).hw x c - referenceDot x c| ≤
      (if split then (0.0000018 : ℝ) else 0.000002) * (absDot x c + 1/(2:ℝ)^44) := by
  obtain ⟨ok,depth,cap,_⟩ := iq1_schedule split
  have bound := (row split).errorBound x c hx hc ok _ depth.le (by split <;> decide)
  rw [row_exact split x c one] at bound
  have hmass := mass_upper (row split) x c hc
  rw [row_exact split _ _ (by simp [one])] at hmass
  have hcap : ((row split).cap : ℝ) ≤ 2^50 := by exact_mod_cast cap
  have small := mul_le_mul_of_nonneg_right hcap (show 0 ≤ pad by norm_num)
  have hm : (row split).mass x c ≤ absDot x c + 1/(2:ℝ)^44 := by
    change _ ≤ absDot x c + _ at hmass
    rw [show (2:ℝ)^50*pad = 1/(2:ℝ)^44 by norm_num] at small
    exact hmass.trans (add_le_add le_rfl small)
  have nonneg := (abs_nonneg _).trans ((row split).sizes x c hx hc).1
  refine ⟨bound.1, bound.2.trans (mul_le_mul ?_ hm nonneg ?_)⟩ <;>
    cases split <;> norm_num [growth,unit32]

end Server60.Bounds
