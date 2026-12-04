import IQ1Row
import Reconstruct.Numerics.Approximate
import Mathlib.Analysis.Complex.ExponentialBounds

open PtxSem.Semantics ErrorBound
namespace Server60.Bounds

-- Include input FTZ to the next FP32 instruction as well as rounding of this
-- instruction's output. The last BF16 conversion reads the unflushed FP32 value.
noncomputable def rn (x : ℝ) := flush (rounded .f32 true x)

private theorem rn_err (x : ℝ) (h : |x| ≤ 2^100) : |rn x-x| ≤ unit32*|x|+2*tiny := by
  have h₁ := (round_safe .f32 (.inl rfl) true x h).2
  have h₂ := (flush_spec (rounded .f32 true x)).2.1
  change |rounded .f32 true x-x| ≤ unit32*|x|+tiny at h₁
  unfold rn
  exact (abs_sub_le _ (rounded .f32 true x) _).trans (by linarith only [h₁,h₂])

noncomputable abbrev logCoeff : ℝ := -12102203 / 8388608

theorem literal_logCoeff : FP.ofBits (𝕜 := ℚ) .fp32 0xbfb8aa3b =
    some ↑(-12102203/8388608 : ℚ) := by native_decide

private theorem log_coeff_err : |logCoeff * Real.log 2 + 1| ≤ 1/10000000 := by
  rw [abs_le]
  constructor <;> linarith only [Real.log_two_gt_d9,Real.log_two_lt_d9]

-- A relative error bound on exp at nearby arguments. The budget is small
-- enough that the reciprocal comparison needs no lower bound on the dot.
private theorem near_exp {x y : ℝ} (h : |x-y| ≤ 0.00008) :
    |Real.exp x - Real.exp y| ≤ 0.0001 * Real.exp y := by
  obtain ⟨lo,hi⟩ := abs_le.mp h
  have upper := (Real.exp_le_exp.mpr hi).trans
    (Real.exp_bound_div_one_sub_of_interval (by norm_num : (0:ℝ) ≤ 0.00008) (by norm_num))
  have lower := Real.add_one_le_exp (x-y)
  have hpos := Real.exp_pos y
  have hratio : |Real.exp (x-y)-1| ≤ 0.0001 := by
    rw [abs_le]; constructor <;> linarith only [upper,lower,lo]
  have hmul := mul_le_mul_of_nonneg_right hratio hpos.le
  rwa [← abs_of_pos hpos, ← abs_mul, sub_mul, abs_of_pos hpos, ← Real.exp_add,
    sub_add_cancel,one_mul] at hmul

private theorem exp_range {g : ℝ} (lo : -32 ≤ g) (hi : g ≤ 10) :
    1/65536 ≤ Real.exp (-g) ∧ Real.exp (-g) ≤ 2^48 := by
  have ln := Real.log_two_gt_d9
  have L : -(16*Real.log 2) ≤ -g := by linarith
  have H : -g ≤ 48*Real.log 2 := by linarith
  have mulLog (n : Nat) : Real.exp ((n:ℝ)*Real.log 2) = 2^n := by
    rw [Real.exp_nat_mul,Real.exp_log (by norm_num : (0:ℝ) < 2)]
  have left := Real.exp_le_exp.mpr L
  have right := Real.exp_le_exp.mpr H
  rw [Real.exp_neg,show Real.exp (16*Real.log 2) = 2^16 from mulLog 16] at left
  rw [show Real.exp (48*Real.log 2) = 2^48 from mulLog 48] at right
  exact ⟨by norm_num at left ⊢; exact left,right⟩

private theorem silicon_exp {g h : ℝ} (lo : -32 ≤ g) (hi : g ≤ 10) (close : |h-g| ≤ 0.000066)
    (y : ℝ) (isa : withinUlps .fp32 2 (Real.exp (rn (h*logCoeff) * Real.log 2)) y) :
    |y-Real.exp (-g)| ≤ 0.00011*Real.exp (-g) ∧
    FP.fit .f32 {ftz := true, approx := true} (y : ExtReal ℝ) = some (y : ExtReal ℝ) ∧
    flush y = y := by
  let a := rn (h*logCoeff)
  let t := Real.exp (a*Real.log 2)
  let z := Real.exp (-g)
  have hh : |h| ≤ 33 := by rw [abs_le] at close ⊢; constructor <;> linarith
  have inp : |h*logCoeff| ≤ 50 := by rw [abs_mul]; norm_num [logCoeff]; linarith
  have ha : |a-h*logCoeff| ≤ 0.000004 := (rn_err _ (by linarith only [inp])).trans (by
    exact (add_le_add (mul_le_mul_of_nonneg_left inp (by norm_num : 0 ≤ unit32)) (le_refl (2*tiny))).trans (by norm_num : unit32*50+2*tiny ≤ (0.000004:ℝ)))
  have ln : |Real.log 2| ≤ 1 := by rw [abs_of_pos (Real.log_pos (by norm_num))]; linarith [Real.log_two_lt_d9]
  have k := mul_le_mul ha ln (abs_nonneg _) (by norm_num : (0:ℝ) ≤ 0.000004)
  have j := mul_le_mul hh log_coeff_err (abs_nonneg _) (by norm_num : (0:ℝ) ≤ 33)
  rw [← abs_mul] at k j
  have herr : |a*Real.log 2 - -g| ≤ 0.00008 := by
    rw [abs_le] at k j close ⊢
    dsimp only [logCoeff] at *
    constructor <;> linarith only [k.1,k.2,j.1,j.2,close.1,close.2]
  have he : |t-z| ≤ 0.0001*z := near_exp herr
  have ap := abs_sub_le_of_withinUlps .fp32 (k := 2) (by norm_num)
    (by norm_num [Spec.Numerics.FloatFormat.fp32,Spec.Numerics.FloatFormat.p]) isa
  have ar : (ulpRel .fp32 2 : ℝ) ≤ 0.000001 := by
    norm_num [ulpRel, Spec.Numerics.FloatFormat.fp32,Spec.Numerics.FloatFormat.p]
  have aa : (ulpAbs .fp32 2 : ℝ) ≤ tiny := by
    norm_num [ulpAbs, Spec.Numerics.FloatFormat.fp32,Spec.Numerics.FloatFormat.p,Spec.Numerics.FloatFormat.emin,tiny]
  have tpos : 0 < t := Real.exp_pos _
  change |y-t| ≤ _ * |t| + _ at ap
  rw [abs_of_pos tpos] at ap
  have err := abs_sub_le y t z
  have ap' : |y-t| ≤ 0.000001*t+tiny := ap.trans (add_le_add (mul_le_mul_of_nonneg_right ar tpos.le) aa)
  have zr := exp_range lo hi
  change 1/65536 ≤ z ∧ z ≤ 2^48 at zr
  have he' := abs_le.mp he
  have closeY : |y-z| ≤ 0.00011*z := by
    linarith only [err,ap',he,he'.2,zr.1,
      show tiny ≤ (0.000000001:ℝ)/65536 by norm_num]
  have cy := abs_le.mp closeY
  have yl : 1/131072 < y := by linarith only [cy.1,zr.1]
  have yh : y < 2^50 := by linarith only [cy.2,zr.2]
  have ya : |y| = y := abs_of_pos (by linarith)
  refine ⟨closeY,?_,?_⟩
  · simp [FP.fit,FTy.fmt,FP.halfSubnormal,FP.halfUlpMax,Spec.Numerics.FloatFormat.fp32,
      Spec.Numerics.FloatFormat.p,Spec.Numerics.FloatFormat.emin,Spec.Numerics.FloatFormat.emax,
      Spec.Numerics.FloatFormat.maxFinite,ya]; split_ifs <;> norm_num at * <;> first | linarith | rcases ‹_ ∨ _› with h|h <;> linarith
  · simp only [flush,ya]; split_ifs <;> first | rfl | norm_num at *; linarith

private theorem reciprocal_error (y z : ℝ) (zr : 1/65536 ≤ z ∧ z ≤ 2^48)
    (err : |y-z| ≤ 0.00011*z) :
    |rn (1/rn (1+y)) - 1/(1+z)| ≤ 0.00014 ∧
    |1+y| ≤ 2^100 ∧ |1/rn (1+y)| ≤ 2^100 := by
  let D := rn (1+y)
  have ye := abs_le.mp err
  have yp : 0 ≤ y := by linarith [zr.1,ye.1]
  have yp' := abs_of_nonneg (by linarith : 0 ≤ 1+y)
  have ds : |1+y| ≤ 2^100 := by rw [yp']; linarith only [ye.2,zr.2]
  have de := rn_err _ ds
  rw [yp'] at de
  change |D-(1+y)| ≤ _ at de
  unfold unit32 at de
  have de' := abs_le.mp de
  have rel : |D-(1+z)| ≤ 0.00012*(1+z) := by
    rw [abs_le]
    constructor <;> linarith only [ye.1,ye.2,de'.1,de'.2,zr.1,show tiny < 0.00000001 by norm_num]
  have dp : 0.999 ≤ D := by have := (abs_le.mp rel).1; linarith [zr.1]
  have zp : 0 < 1+z := by linarith [zr.1]
  have dp' : 0 < D := by linarith
  have ir : |1/D| ≤ 2 := by rw [abs_of_pos (by positivity),div_le_iff₀ dp']; linarith
  have inv : |1/D - 1/(1+z)| ≤ 0.00013 := by
    rw [div_sub_div _ _ dp'.ne' zp.ne',abs_div,abs_of_pos (mul_pos dp' zp)]
    apply (div_le_iff₀ (mul_pos dp' zp)).mpr
    rw [one_mul,mul_one,abs_sub_comm]
    have h := mul_le_mul_of_nonneg_right dp zp.le
    linarith only [h,rel, zp]
  have isafe : |1/D| ≤ 2^100 := by linarith only [ir]
  refine ⟨?_,ds,isafe⟩
  have round := rn_err (1/D) isafe
  unfold unit32 at round
  have h := abs_sub_le (rn (1/D)) (1/D) (1/(1+z))
  change |rn (1/D) - _| ≤ _
  linarith only [h,inv,ir,round,show tiny < 0.00000001 by norm_num]

noncomputable def clampUp (u : ℝ) := max (-10) (min 10 u)
-- PTX applies max(-10, U) before min(10, U). Either selected operand
-- already survives FTZ between the instructions.
theorem emitted_up_clamp (u : ℝ) :
    flush (min 10 (flush (max (-10) (flush u)))) = flush (clampUp (flush u)) := by
  have idem : flush (flush u) = flush u := by
    unfold flush
    split_ifs <;> rfl
  have m : flush (max (-10) (flush u)) = max (-10) (flush u) := by
    rcases le_total (-10) (flush u) with h|h
    · simpa only [max_eq_right h] using idem
    · rw [max_eq_left h]; norm_num [flush]
  rw [m]
  congr 1
  unfold clampUp
  grind

noncomputable def target (gate up : ℝ) : ℝ :=
  let g := min 10 gate
  (g / (1+Real.exp (-g))) * clampUp up

-- The pre-store result uses the multiply by the reciprocal and the multiply
-- by up in their actual order. The last instruction converts FP32 to BF16.
noncomputable def beforeStore (g u y : ℝ) :=
  rounded .f32 true (rn (g * rn (1/rn (1+y))) * u)

private theorem min_dist (a b k : ℝ) : |min k a - min k b| ≤ |a-b| := by
  rcases le_total a k with h|h <;> rcases le_total b k with j|j <;>
    simp [h,j] <;> rw [abs_le] <;> grind [le_abs_self,neg_le_abs]
private theorem clamp_dist (a b : ℝ) : |clampUp a-clampUp b| ≤ |a-b| := by
  apply le_trans _ (min_dist a b 10)
  unfold clampUp
  generalize min 10 a = x, min 10 b = y
  rcases le_total x (-10) with h|h <;> rcases le_total y (-10) with j|j <;>
    simp [h,j] <;> rw [abs_le] <;> grind [le_abs_self,neg_le_abs]

private theorem clip_size (a : ℝ) : |clampUp a| ≤ 10 := by
  rw [abs_le]; unfold clampUp; constructor <;> grind

private theorem silu_size (g : ℝ) (hg : g ≤ 10) : |g/(1+Real.exp (-g))| ≤ 10 := by
  have ep := Real.exp_pos (-g)
  rw [abs_div,abs_of_pos (by positivity : 0 < 1+Real.exp (-g)),div_le_iff₀ (by positivity)]
  rcases le_total 0 g with h|h
  · rw [abs_of_nonneg h]; linarith
  · rw [abs_of_nonpos h]; linarith [Real.add_one_le_exp (-g)]

-- `y` is any finite exp2 approximation allowed by TensorLean's ISA contract.
-- No particular approximation implementation is required.
def Safe32 (x : ℝ) := hwFit .f32 (mods true) (x : ExtReal ℝ) = some (rounded .f32 true x : ExtReal ℝ)

def StoreFits (h v y : ℝ) :=
  let r := rn (1/rn (1+y))
  Safe32 (h*logCoeff) ∧ Safe32 (1+y) ∧ Safe32 (1/rn (1+y)) ∧ Safe32 (h*r) ∧ Safe32 (rn (h*r)*v)

theorem bounded_store (gate up G U y : ℝ)
    (rangeG : -32 ≤ gate) (dg : |G-gate| ≤ 0.000065) (du : |U-up| ≤ 0.000065)
    (h v : ℝ)
    (isa : withinUlps .fp32 2 (Real.exp (rn (h*logCoeff)*Real.log 2)) y)
    (hh : h = flush (min 10 (flush G))) (hv : v = flush (clampUp (flush U))) :
    let p := beforeStore h v y
    FP.fit .f32 {ftz := true, approx := true} (y : ExtReal ℝ) = some (y : ExtReal ℝ) ∧
    StoreFits h v y ∧
    hwFit .bf16 (mods false) (p : ExtReal ℝ) = some (rounded .bf16 false p : ExtReal ℝ) ∧
    |p-target gate up| ≤ 0.05 ∧ |rounded .bf16 false p-target gate up| ≤ 0.45 := by
  let g := min 10 gate
  let u := clampUp up
  let z := Real.exp (-g)
  let r := rn (1/rn (1+y))
  have gmin : -32 ≤ g := le_min (by norm_num) rangeG
  have gmax : g ≤ 10 := min_le_left ..
  have gabs : |g| ≤ 32 := abs_le.mpr ⟨gmin,by linarith⟩
  have eG : |h-g| ≤ 0.000066 := by
    have a := abs_sub_le h (min 10 (flush G)) g
    have b := min_dist (flush G) gate 10
    have d := abs_sub_le (flush G) G gate
    change |min 10 (flush G)-g| ≤ _ at b
    rw [hh] at a ⊢
    exact (a.trans (add_le_add (flush_spec _).2.1 (b.trans (d.trans (add_le_add (flush_spec _).2.1 dg))))).trans (by norm_num)
  have eU : |v-u| ≤ 0.000066 := by
    have a := abs_sub_le v (clampUp (flush U)) u
    have b := clamp_dist (flush U) up
    have d := abs_sub_le (flush U) U up
    change |clampUp (flush U)-u| ≤ _ at b
    rw [hv] at a ⊢
    exact (a.trans (add_le_add (flush_spec _).2.1 (b.trans (d.trans (add_le_add (flush_spec _).2.1 du))))).trans (by norm_num)
  have vabs : |v| ≤ 10 := by rw [hv]; exact (flush_spec _).2.2.trans (clip_size _)
  have ex := silicon_exp gmin gmax eG y isa
  obtain ⟨er,ds,rs⟩ := reciprocal_error y z (exp_range gmin gmax) ex.1
  change |r-1/(1+z)| ≤ _ at er
  have posz : 0 < z := Real.exp_pos _
  have frac : |1/(1+z)| ≤ 1 := by rw [abs_of_pos (by positivity),div_le_iff₀ (by positivity)]; linarith
  have rabs : |r| ≤ 1.001 := by
    have a := abs_add_le (r-1/(1+z)) (1/(1+z)); rw [sub_add_cancel] at a; linarith
  have habs : |h| ≤ 33 := by
    have a := abs_add_le (h-g) g; rw [sub_add_cancel] at a; linarith
  have mabs : |h*r| ≤ 34 := by rw [abs_mul]; nlinarith only [mul_le_mul habs rabs (abs_nonneg _) (by norm_num : (0:ℝ) ≤ 33)]
  let s := g/(1+z)
  have sabs : |s| ≤ 10 := silu_size g gmax
  have pre : |h*r-s| ≤ 0.0047 := by
    have eq : h*r-s = (h-g)*r + g*(r-1/(1+z)) := by dsimp [s]; ring
    rw [eq]
    have m := abs_add_le ((h-g)*r) (g*(r-1/(1+z)))
    simp only [abs_mul] at m
    linarith only [m,mul_le_mul eG rabs (abs_nonneg _) (by norm_num : (0:ℝ) ≤ 0.000066),
      mul_le_mul gabs er (abs_nonneg _) (by norm_num : (0:ℝ) ≤ 32)]
  have prod := rn_err (h*r) (by linarith only [mabs])
  unfold unit32 at prod
  have lerr := abs_sub_le (rn (h*r)) (h*r) s
  have e : |rn (h*r)-s| ≤ 0.00471 := by linarith only [lerr,pre,prod,mabs,show tiny < 0.0000001 by norm_num]
  have fin : |rn (h*r)*v - s*u| ≤ 0.048 := by
    rw [show rn (h*r)*v-s*u = (rn (h*r)-s)*v+s*(v-u) by ring]
    have m := abs_add_le ((rn (h*r)-s)*v) (s*(v-u))
    simp only [abs_mul] at m
    linarith only [m,mul_le_mul e vabs (abs_nonneg _) (by norm_num : (0:ℝ) ≤ 0.00471),
      mul_le_mul sabs eU (abs_nonneg _) (by norm_num : (0:ℝ) ≤ 10)]
  have targetSize : |s*u| ≤ 100 := by
    rw [abs_mul]; linarith only [mul_le_mul sabs (show |u| ≤ 10 from clip_size up) (abs_nonneg _) (by norm_num : (0:ℝ) ≤ 10)]
  have size : |rn (h*r)*v| ≤ 101 := by
    have b := abs_add_le (rn (h*r)*v-s*u) (s*u); rw [sub_add_cancel] at b; linarith
  have fp := (round_safe .f32 (.inl rfl) true _ (by linarith only [size] : |rn (h*r)*v| ≤ 2^100)).2
  change |beforeStore h v y - rn (h*r)*v| ≤ unit32*|rn (h*r)*v|+tiny at fp
  unfold unit32 at fp
  have pErr := abs_sub_le (beforeStore h v y) (rn (h*r)*v) (s*u)
  have pe : |beforeStore h v y-s*u| ≤ 0.05 := by linarith only [fp,fin,pErr,size,show tiny < 0.000001 by norm_num]
  have ps : |beforeStore h v y| ≤ 101 := by
    have b := abs_add_le (beforeStore h v y-s*u) (s*u); rw [sub_add_cancel] at b; linarith
  have bf := round_safe .bf16 (.inr rfl) false (beforeStore h v y) (by linarith only [ps])
  have logSafe : |h*logCoeff| ≤ 2^100 := by rw [abs_mul]; norm_num [logCoeff]; linarith
  have safe (a : ℝ) (ha : |a| ≤ 2^100) : Safe32 a := (round_safe .f32 (.inl rfl) true a ha).1
  refine ⟨ex.2.1,⟨safe _ logSafe,safe _ ds,safe _ rs,safe _ (by linarith only [mabs]),safe _ (by linarith only [size])⟩,bf.1,pe,?_⟩
  change |rounded .bf16 false _ - s*u| ≤ _
  have tri := abs_sub_le (rounded .bf16 false (beforeStore h v y)) (beforeStore h v y) (s*u)
  have be : |rounded .bf16 false (beforeStore h v y) - _| ≤ (1/256)*|beforeStore h v y|+tiny := bf.2
  linarith only [tri,be,ps,pe,show tiny < 0.000001 by norm_num]

-- One routed output channel of either 5120-wide specialization. The
-- upstream ISA predicate covers every allowed normal exp2 approximation.
theorem iq1_stored_bound (split : Bool) (x : Nat → ℝ) (gate up : Coeff → ℝ)
    (hx : ∀ i, |x i| ≤ 192)
    (hg : ∀ a, |gate a| ≤ a.cap) (hu : ∀ a, |up a| ≤ a.cap)
    (og : gate .one = 1) (ou : up .one = 1)
    (sg : absDot x gate ≤ 32) (su : absDot x up ≤ 32) (y : ℝ) :
    let g := flush (min 10 (flush ((row split).hw x gate)))
    let u := flush (clampUp (flush ((row split).hw x up)))
    let p := beforeStore g u y
    let ref := target (referenceDot x gate) (referenceDot x up)
    withinUlps .fp32 2 (Real.exp (rn (g*logCoeff)*Real.log 2)) y →
    (row split).FiniteOps x gate ∧ (row split).FiniteOps x up ∧
    FP.fit .f32 {ftz := true, approx := true} (y : ExtReal ℝ) = some (y : ExtReal ℝ) ∧
    StoreFits g u y ∧
    hwFit .bf16 (mods false) (p : ExtReal ℝ) = some (rounded .bf16 false p : ExtReal ℝ) ∧
    |p-ref| ≤ 0.05 ∧ |rounded .bf16 false p-ref| ≤ 0.45 := by
  intro g u p ref isa
  have proj (c : Coeff → ℝ) (hc : ∀ a, |c a| ≤ a.cap) (one : c .one = 1) (s : absDot x c ≤ 32) :
      (row split).FiniteOps x c ∧ |(row split).hw x c-referenceDot x c| ≤ 0.000065 := by
    obtain ⟨f,e⟩ := projection_bound split x c hx hc one
    refine ⟨f,e.trans ?_⟩
    cases split <;> simp only [Bool.false_eq_true,ite_false,ite_true] <;> linarith only [s]
  obtain ⟨fg,eg⟩ := proj gate hg og sg
  obtain ⟨fu,eu⟩ := proj up hu ou su
  have low := (abs_le.mp ((reference_abs_le x gate og).trans sg)).1
  exact ⟨fg,fu,bounded_store _ _ _ _ y low eg eu g u isa rfl rfl⟩


-- The real SiLU derivative is bounded on the whole line, including gates
-- close to zero where a relative projection-error bound is unusable.
private theorem silu_dist (a b : ℝ) :
    |a/(1+Real.exp (-a))-b/(1+Real.exp (-b))| ≤ 2*|a-b| := by
  let f := fun t : ℝ => t/(1+Real.exp (-t))
  let df := fun t : ℝ => ((1+Real.exp (-t)) + t*Real.exp (-t))/(1+Real.exp (-t))^2
  have deriv (t : ℝ) : HasDerivAt f (df t) t := by
    have e := (Real.hasDerivAt_exp (-t)).comp t (hasDerivAt_id t).neg
    have h := (hasDerivAt_id t).div ((hasDerivAt_const t (1:ℝ)).add e)
      (by dsimp; positivity)
    change HasDerivAt f ((1 * (1+Real.exp (-t)) - t*(0+Real.exp (-t) * -1))/(1+Real.exp (-t))^2) t at h
    convert h using 1
    dsimp [df]; ring
  have lim (t : ℝ) : |df t| ≤ 2 := by
    let z := Real.exp (-t)
    have hz : 0 < z := Real.exp_pos _
    have term : |t| * z ≤ (1+z)^2 := by
      rcases le_total 0 t with h|h
      · rw [abs_of_nonneg h]
        have est := mul_le_mul_of_nonneg_right (Real.add_one_le_exp t) hz.le
        have inv : Real.exp t * z = 1 := by dsimp [z]; rw [← Real.exp_add]; simp
        nlinarith only [est,inv,hz,sq_nonneg z]
      · rw [abs_of_nonpos h]
        have est := mul_le_mul_of_nonneg_right (Real.add_one_le_exp (-t)) hz.le
        change (-t+1)*z ≤ z*z at est
        nlinarith only [est,hz]
    change |((1+z)+t*z)/(1+z)^2| ≤ 2
    rw [abs_div,abs_of_pos (by positivity : 0 < (1+z)^2),div_le_iff₀ (by positivity)]
    have tri := abs_add_le (1+z) (t*z)
    rw [abs_of_pos (by positivity : 0 < 1+z), abs_mul, abs_of_pos hz] at tri
    nlinarith only [tri,term,hz,sq_nonneg z]
  have m := (convex_univ : Convex ℝ (Set.univ : Set ℝ)).norm_image_sub_le_of_norm_hasDerivWithin_le
    (fun x _ => (deriv x).hasDerivWithinAt) (fun x _ => by simpa only [Real.norm_eq_abs] using lim x)
    (Set.mem_univ b) (Set.mem_univ a)
  simpa only [Real.norm_eq_abs] using m

theorem target_dist (g u G U : ℝ) :
    |target G U-target g u| ≤ 20*|G-g|+10*|U-u| := by
  let s := fun t : ℝ => min 10 t/(1+Real.exp (-(min 10 t)))
  have ds : |s G-s g| ≤ 2*|G-g| :=
    (silu_dist _ _).trans (mul_le_mul_of_nonneg_left (min_dist G g 10) (by norm_num))
  have mag : |s g| ≤ 10 := silu_size _ (min_le_left ..)
  change |s G * clampUp U - s g * clampUp u| ≤ _
  rw [show s G * clampUp U - s g * clampUp u =
    (s G-s g)*clampUp U + s g*(clampUp U-clampUp u) by ring]
  have m := abs_add_le ((s G-s g)*clampUp U) (s g*(clampUp U-clampUp u))
  simp only [abs_mul] at m
  linarith only [m,mul_le_mul ds (clip_size U) (abs_nonneg _) (by positivity),
    mul_le_mul mag (clamp_dist U u) (abs_nonneg _) (by norm_num : (0:ℝ) ≤ 10)]

-- In the entire clamped output range the BF16 spacing is at most 1/2.
-- Half that spacing is tighter than a uniform relative rounding estimate.
private theorem bf16_quarter (p : ℝ) (hp : |p| ≤ 101) :
    |rounded .bf16 false p-p| ≤ 0.25 := by
  let fmt := FTy.bf16.fmt
  let v := roundBy fmt (some .rn) p
  have logBound : Int.log 2 |p| ≤ 6 := by
    rcases eq_or_ne p 0 with rfl|nz
    · norm_num
    · by_contra! bad
      have h' := (Int.zpow_le_iff_le_log (b := 2) (by norm_num) (abs_pos.mpr nz)).mpr
        (show (7:ℤ) ≤ Int.log 2 |p| by omega)
      norm_num at h'; linarith
  have grid : Spec.Numerics.ulp fmt.p fmt.emin p ≤ (2:ℝ)^(-1:ℤ) := by
    unfold Spec.Numerics.ulp
    apply zpow_le_zpow_right₀ (by norm_num)
    change max (Int.log 2 |p|) (-126) - (8-1) ≤ -1
    omega
  have step : |v-p| ≤ 0.25 := (abs_roundTo_sub_le_half_ulp fmt.p fmt.emin p).trans (by
    norm_num at grid; linarith only [grid])
  have finite := (round_safe .bf16 (.inr rfl) false p (by linarith only [hp])).1
  have hw : FP.fit .bf16 (mods false) (v : ExtReal ℝ) = some (rounded .bf16 false p : ExtReal ℝ) := finite
  rcases fit_eq_coe_cases _ _ hw with ⟨zero,sm | ⟨ff,_⟩⟩ | exactVal | clamped
  · have vz : v = 0 := roundBy_eq_zero fmt _ p (by
      change |v| < _
      exact sm.trans_le (by norm_num [fmt,FP.halfSubnormal,FTy.fmt,Spec.Numerics.FloatFormat.bf16,
        Spec.Numerics.FloatFormat.p,Spec.Numerics.FloatFormat.emin]))
    rw [zero,← vz]; exact step
  · contradiction
  · rwa [exactVal]
  · rw [clamped]
    exact (abs_clamp_sub_le (by
      exact hp.trans (by norm_num [FTy.fmt,Spec.Numerics.FloatFormat.bf16,
        Spec.Numerics.FloatFormat.maxFinite,Spec.Numerics.FloatFormat.emax]))).trans step

-- Sufficient input inequalities for both summation orders. The signed gate
-- can be small even when the sum of absolute products is large.
theorem iq1_stored_bound_wide (split : Bool) (x : Nat → ℝ) (gate up : Coeff → ℝ)
    (hx : ∀ i, |x i| ≤ 192) (hg : ∀ a, |gate a| ≤ a.cap) (hu : ∀ a, |up a| ≤ a.cap)
    (og : gate .one = 1) (ou : up .one = 1)
    (sg : absDot x gate ≤ 256) (su : absDot x up ≤ 256)
    (lower : -31 ≤ referenceDot x gate) (y : ℝ) :
    let g := flush (min 10 (flush ((row split).hw x gate)))
    let u := flush (clampUp (flush ((row split).hw x up)))
    let p := beforeStore g u y
    let ref := target (referenceDot x gate) (referenceDot x up)
    withinUlps .fp32 2 (Real.exp (rn (g*logCoeff)*Real.log 2)) y →
    (row split).FiniteOps x gate ∧ (row split).FiniteOps x up ∧
    FP.fit .f32 {ftz := true, approx := true} (y : ExtReal ℝ) = some (y : ExtReal ℝ) ∧
    StoreFits g u y ∧ hwFit .bf16 (mods false) (p : ExtReal ℝ) = some (rounded .bf16 false p : ExtReal ℝ) ∧
    |p-ref| ≤ 0.066 ∧ |rounded .bf16 false p-ref| ≤ 0.316 := by
  intro g u p ref isa
  have proj (c : Coeff → ℝ) (hc : ∀ a, |c a| ≤ a.cap) (one : c .one = 1) (s : absDot x c ≤ 256) :
      (row split).FiniteOps x c ∧ |(row split).hw x c-referenceDot x c| ≤ 0.000513 := by
    obtain ⟨finite,e⟩ := projection_bound split x c hx hc one
    refine ⟨finite,e.trans ?_⟩
    cases split <;> simp only [Bool.false_eq_true,ite_false,ite_true] <;> linarith only [s]
  obtain ⟨fg,eg⟩ := proj gate hg og sg
  obtain ⟨fu,eu⟩ := proj up hu ou su
  let G := (row split).hw x gate
  let U := (row split).hw x up
  have lo : -32 ≤ G := by linarith only [(abs_le.mp eg).1,lower]
  obtain ⟨ok,ops,bf,ep,_⟩ := bounded_store G U G U y lo (by norm_num) (by norm_num) g u isa rfl rfl
  have dist := target_dist (referenceDot x gate) (referenceDot x up) G U
  change |target G U-ref| ≤ _ at dist
  change |G-referenceDot x gate| ≤ _ at eg
  change |U-referenceDot x up| ≤ _ at eu
  have de : |target G U-ref| ≤ 0.016 := by linarith only [dist,eg,eu]
  refine ⟨fg,fu,ok,ops,bf,?_,?_⟩
  · exact (abs_sub_le p (target G U) ref).trans (by linarith only [ep,de])
  · have ts : |target G U| ≤ 100 := by
      unfold target
      rw [abs_mul]
      exact (mul_le_mul (silu_size _ (min_le_left ..)) (clip_size U) (abs_nonneg _) (by norm_num)).trans (by norm_num)
    have t := abs_add_le (p-target G U) (target G U)
    rw [sub_add_cancel] at t
    change |p-target G U| ≤ 0.05 at ep
    have quarter := bf16_quarter p (by linarith only [t,ep,ts])
    exact (abs_sub_le _ p ref).trans (by linarith only [quarter,ep,de,abs_sub_le p (target G U) ref])

end Server60.Bounds
