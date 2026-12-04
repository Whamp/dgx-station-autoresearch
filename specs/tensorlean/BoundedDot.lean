import Reconstruct.Numerics.FloatSemantics

open PtxSem.Semantics ErrorBound Spec.Numerics
namespace Server60.Bounds

noncomputable abbrev unit32 : ℝ := 1 / 16777216
noncomputable abbrev tiny : ℝ := 1 / (2:ℝ)^120
noncomputable abbrev pad : ℝ := 1 / (2:ℝ)^94
noncomputable abbrev growth : ℝ := 1 + unit32

def mods (ftz : Bool) : FMods := {rnd := some .rn, ftz := ftz}

-- A real representative is only used after proving hwFit produces a finite value.
noncomputable def rounded (t : FTy) (ftz : Bool) (x : ℝ) : ℝ :=
  ((hwFit t (mods ftz) (x : ExtReal ℝ)).bind ExtReal.toReal?).getD 0

theorem round_safe (t : FTy) (ht : t = .f32 ∨ t = .bf16) (ftz : Bool) (x : ℝ)
    (hx : |x| ≤ 2^100) :
    hwFit t (mods ftz) (x : ExtReal ℝ) = some (rounded t ftz x : ExtReal ℝ) ∧
    |rounded t ftz x - x| ≤ (if t == .f32 then unit32 else 1/256) * |x| + tiny := by
  let m := mods ftz
  let r := roundBy t.fmt m.rnd x
  have hu : roundUnit t.fmt m.rnd = (if t == .f32 then unit32 else 1/256 : ℝ) := by
    rcases ht with rfl|rfl <;> norm_num [m, mods, roundUnit, FTy.fmt, FloatFormat.fp32, FloatFormat.bf16, FloatFormat.p]
  have he : (roundEta t.fmt m.rnd : ℝ) ≤ 1 := by
    rcases ht with rfl|rfl <;> norm_num [m, mods, roundEta, FTy.fmt, FloatFormat.fp32, FloatFormat.bf16, FloatFormat.emin, FloatFormat.p]
  have htiny : (fitEta t.fmt m : ℝ) ≤ tiny := by
    rcases ht with rfl|rfl <;> cases ftz <;> norm_num [m, mods, fitEta, roundEta, FTy.fmt, FloatFormat.fp32, FloatFormat.bf16, FloatFormat.emin, FloatFormat.p]
  have hunit : (roundUnit t.fmt m.rnd : ℝ) ≤ 1 := by rw [hu]; split <;> norm_num
  have hround := abs_roundBy_sub_le t.fmt m.rnd x
  have size := abs_add_le (r-x) x
  rw [sub_add_cancel] at size
  have hr : |r| ≤ 2^102 := by
    change |r-x| ≤ _ at hround
    nlinarith [mul_le_mul_of_nonneg_right hunit (abs_nonneg x)]
  have hm : (2^103 : ℝ) ≤ (t.fmt.maxFinite : ℝ) := by
    rcases ht with rfl|rfl <;> norm_num [FTy.fmt, FloatFormat.fp32, FloatFormat.bf16, FloatFormat.maxFinite, FloatFormat.emax]
  have hh : (0 : ℝ) < FP.halfUlpMax t.fmt := by unfold FP.halfUlpMax; positivity
  have pos : ¬ (t.fmt.maxFinite : ℝ) + FP.halfUlpMax t.fmt ≤ r := by
    have := (abs_le.mp hr).2; linarith
  have neg : ¬ r ≤ -((t.fmt.maxFinite : ℝ) + FP.halfUlpMax t.fmt) := by
    have := (abs_le.mp hr).1; linarith
  have finite : ∃ v : ℝ, hwFit t m (x : ExtReal ℝ) = some (v : ExtReal ℝ) := by
    change ∃ v : ℝ, FP.fit t m (r : ExtReal ℝ) = some (v : ExtReal ℝ)
    unfold FP.fit
    have neg' : ¬r + (t.fmt.maxFinite : ℝ) ≤ -FP.halfUlpMax t.fmt := by linarith only [neg]
    simp [show m.rnd = some .rn from rfl, pos, neg']
    split <;> exact ⟨_,rfl⟩
  obtain ⟨v,hv⟩ := finite
  have eq : rounded t ftz x = v := by simp [rounded, show mods ftz = m from rfl, hv]
  rw [eq]
  refine ⟨hv, ?_⟩
  have h := abs_hwFit_sub_le t m hv (by linarith : |x| ≤ t.fmt.maxFinite)
  rw [hu] at h
  exact h.trans (add_le_add le_rfl htiny)

noncomputable def flush (x : ℝ) : ℝ := if |x| < 2^(-126 : ℤ) then 0 else x

theorem flush_spec (x : ℝ) :
    FP.flushIn .f32 (mods true) (x : ExtReal ℝ) = (flush x : ExtReal ℝ) ∧
    |flush x - x| ≤ tiny ∧ |flush x| ≤ |x| := by
  unfold flush FP.flushIn
  change (if true = true ∧ |x| < (2:ℝ)^(-126 : ℤ) then _ else _) = _ ∧ _
  split_ifs <;> simp_all <;> linarith [show (2:ℝ)^(-126 : ℤ) ≤ tiny by norm_num]

-- Coefficients are exact normal (or zero) FP32 values: BF16 codebook entries,
-- a finite FP16 block scale times an odd integer <= 15, and 1 for a warp add.
inductive Coeff | quant (i : Nat) | scale (i : Nat) | one deriving DecidableEq
inductive Expr | zero | input (i : Nat) | mac (a : Coeff) (left acc : Expr) deriving BEq

def Coeff.cap : Coeff → Nat | .quant _ => 2 | .scale _ => 1000000 | .one => 1
def Expr.cap : Expr → Nat
  | .zero => 0 | .input _ => 192
  | .mac a l r => a.cap*l.cap+r.cap+a.cap+3

def Expr.depth : Expr → Nat
  | .zero | .input _ => 0 | .mac _ l r => max l.depth r.depth + 1

def Expr.checked : Expr → Bool
  | .zero | .input _ => true
  | .mac a l r => l.checked && r.checked && decide ((Expr.mac a l r).cap ≤ 2^50)

noncomputable def Expr.exact (x : Nat → ℝ) (c : Coeff → ℝ) : Expr → ℝ
  | .zero => 0 | .input i => x i | .mac a l r => c a * l.exact x c + r.exact x c

noncomputable def Expr.mass (x : Nat → ℝ) (c : Coeff → ℝ) : Expr → ℝ
  | .zero => 0 | .input i => |x i|
  | .mac a l r => |c a| * l.mass x c + r.mass x c + (|c a| + 3)*pad

noncomputable def Expr.hw (x : Nat → ℝ) (c : Coeff → ℝ) : Expr → ℝ
  | .zero => 0 | .input i => x i
  | .mac a l r => rounded .f32 true (c a * flush (l.hw x c) + flush (r.hw x c))

-- This condition is a conclusion of the bound: no overflowing node is
-- silently replaced by rounded's default. Every recursive result is finite.
def Expr.FiniteOps (x : Nat → ℝ) (c : Coeff → ℝ) : Expr → Prop
  | .zero | .input _ => True
  | .mac a l r => l.FiniteOps x c ∧ r.FiniteOps x c ∧
    hwFit .f32 (mods true) ((c a * flush (l.hw x c) + flush (r.hw x c) : ℝ) : ExtReal ℝ) =
      some ((Expr.mac a l r).hw x c : ExtReal ℝ)

private theorem affine_abs (a l r : ℝ) : |a*l+r| ≤ |a| * |l|+|r| := by
  simpa [abs_mul] using abs_add_le (a*l) r

private theorem affine_diff (a l r L R : ℝ) :
    |(a*l+r)-(a*L+R)| ≤ |a| * |l-L|+|r-R| := by
  convert affine_abs a (l-L) (r-R) using 2; ring

theorem Expr.sizes (e : Expr) (x : Nat → ℝ) (c : Coeff → ℝ)
    (hx : ∀ i, |x i| ≤ 192) (hc : ∀ a, |c a| ≤ a.cap) :
    |e.exact x c| ≤ e.mass x c ∧ e.mass x c ≤ e.cap := by
  induction e with
  | zero => simp [exact, mass, cap]
  | input i => simpa [exact,mass,cap] using hx i
  | mac a l r il ir =>
    simp only [exact, mass, cap, Nat.cast_add, Nat.cast_mul, Nat.cast_ofNat]
    constructor
    · have := mul_le_mul_of_nonneg_left il.1 (abs_nonneg (c a))
      exact (affine_abs ..).trans ((add_le_add this ir.1).trans (le_add_of_nonneg_right (mul_nonneg (by positivity) (by norm_num : 0 ≤ pad))))
    · have hm := mul_le_mul (hc a) il.2 ((abs_nonneg _).trans il.1) (Nat.cast_nonneg _)
      have hp := mul_le_mul_of_nonneg_left (show pad ≤ 1 by norm_num) (show 0 ≤ |c a|+3 by positivity)
      linarith [hc a, ir.2]

theorem Expr.errorBound (e : Expr) (x : Nat → ℝ) (c : Coeff → ℝ)
    (hx : ∀ i, |x i| ≤ 192) (hc : ∀ a, |c a| ≤ a.cap) (ok : e.checked = true)
    (n : Nat) (hn : e.depth ≤ n) (hmax : n ≤ 33) :
    e.FiniteOps x c ∧ |e.hw x c - e.exact x c| ≤ (growth^n-1)*e.mass x c := by
  have onepow (k : Nat) : (1 : ℝ) ≤ growth^k := one_le_pow₀ (by norm_num : 1 ≤ growth)
  induction e generalizing n with
  | zero => simp [FiniteOps, hw, exact, mass]
  | input i =>
    simp only [FiniteOps, hw, exact, mass, sub_self, abs_zero, true_and]
    exact mul_nonneg (sub_nonneg.mpr (onepow _)) (abs_nonneg _)
  | mac a l r il ir =>
    cases n with
    | zero => simp [depth] at hn
    | succ n =>
      simp only [checked, Bool.and_eq_true, decide_eq_true_eq] at ok
      have depthLR : l.depth ≤ n ∧ r.depth ≤ n := by simpa [depth] using hn
      obtain ⟨fl,el⟩ := il ok.1.1 n depthLR.1 (by omega)
      obtain ⟨fr,er⟩ := ir ok.1.2 n depthLR.2 (by omega)
      let A := |c a|
      let S := A*l.mass x c + r.mass x c
      let G := growth^n
      let v := c a * flush (l.hw x c) + flush (r.hw x c)
      have hl := (l.sizes x c hx hc).1
      have hr := (r.sizes x c hx hc).1
      have hA : 0 ≤ A := abs_nonneg _
      have hS : 0 ≤ S := add_nonneg (mul_nonneg hA ((abs_nonneg _).trans hl)) ((abs_nonneg _).trans hr)
      have hg : 1 ≤ G := onepow _
      have hg2 : G ≤ 2 := by
        calc G ≤ growth^33 := pow_le_pow_right₀ (by norm_num) (by omega)
             _ ≤ 2 := by norm_num
      have hwl : |l.hw x c| ≤ G*l.mass x c := by
        have h := abs_add_le (l.hw x c-l.exact x c) (l.exact x c)
        rw [sub_add_cancel] at h
        change _ ≤ (G-1)*_ at el
        linarith only [h,el,hl]
      have hwr : |r.hw x c| ≤ G*r.mass x c := by
        have h := abs_add_le (r.hw x c-r.exact x c) (r.exact x c)
        rw [sub_add_cancel] at h
        change _ ≤ (G-1)*_ at er
        linarith only [h,er,hr]
      have lf := (flush_spec (l.hw x c)).2
      have rf := (flush_spec (r.hw x c)).2
      have hv : |v| ≤ G*S := by
        have h := affine_abs (c a) (flush (l.hw x c)) (flush (r.hw x c))
        have k := mul_le_mul_of_nonneg_left (lf.2.trans hwl) hA
        change _ ≤ A*_+_ at h
        dsimp only [v,S]; nlinarith only [h,k,rf.2.trans hwr]
      have massCap := ((Expr.mac a l r).sizes x c hx hc).2
      have sc : S ≤ (2:ℝ)^50 := by
        have top : ((Expr.mac a l r).cap : ℝ) ≤ 2^50 := by exact_mod_cast ok.2
        change S + (A+3)*pad ≤ _ at massCap
        linarith only [top,massCap,mul_nonneg (by linarith : 0 ≤ A+3) (show 0 ≤ pad by norm_num)]
      have safe := round_safe .f32 (Or.inl rfl) true v (by
        have h := mul_le_mul hg2 sc hS (by norm_num)
        linarith only [hv,h])
      refine ⟨⟨fl,fr,safe.1⟩, ?_⟩
      have old := affine_diff (c a) (flush (l.hw x c)) (flush (r.hw x c)) (l.exact x c) (r.exact x c)
      have lc := abs_sub_le (flush (l.hw x c)) (l.hw x c) (l.exact x c)
      have rc := abs_sub_le (flush (r.hw x c)) (r.hw x c) (r.exact x c)
      have leL := lc.trans (add_le_add lf.1 el)
      have leR := rc.trans (add_le_add rf.1 er)
      have k := mul_le_mul_of_nonneg_left leL hA
      change |v - (Expr.mac a l r).exact x c| ≤ A*_+_ at old
      have errv : |v - (Expr.mac a l r).exact x c| ≤ (G-1)*S+(A+1)*tiny := by
        dsimp only [S,G]; nlinarith only [old,k,leR]
      have last := abs_sub_le (rounded .f32 true v) v ((Expr.mac a l r).exact x c)
      have rounderr : |rounded .f32 true v-v| ≤ unit32*(G*S)+tiny :=
        safe.2.trans (add_le_add (mul_le_mul_of_nonneg_left hv (by norm_num : 0 ≤ unit32)) le_rfl)
      have hp : (A+1)*tiny+tiny ≤ (G*growth-1)*((A+3)*pad) := by
        have gu : unit32 ≤ G*growth-1 := by norm_num [growth,unit32]; linarith only [hg]
        have k' := mul_le_mul_of_nonneg_right gu (mul_nonneg (by linarith : 0 ≤ A+3) (by norm_num : 0 ≤ pad))
        apply le_trans _ k'
        norm_num [tiny,pad,unit32]
        linarith only [hA]
      change |rounded .f32 true v - _| ≤ (growth^(n+1)-1)*(S+(A+3)*pad)
      rw [pow_succ]; change _ ≤ (G*growth-1)*_
      dsimp only [growth] at *
      nlinarith only [last,rounderr,errv,hp]

end Server60.Bounds
