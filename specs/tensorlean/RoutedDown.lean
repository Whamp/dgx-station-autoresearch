import Reconstruct.Numerics.FloatSemantics

namespace Server60.RoutedDown

/-- The CUDA block assigns one warp per route and two output channels per block. -/
theorem owners (warp : Nat) (bound : warp < 12) :
    warp / 6 < 2 ∧ warp % 6 < 6 ∧ warp / 6 * 6 + warp % 6 = warp := by omega

/-- A missing route makes no contribution. All remaining terms keep their FP32 FMA order. -/
def sumRoutes {F : Type} (enabled : Nat → Bool) (dot : Nat → F)
    (fma : Nat → F → F → F) (seed : F) : F :=
  (List.range 6).foldl (fun acc i => if enabled i then fma i (dot i) acc else acc) seed

theorem sameRoutedBits {F : Type} (enabled : Nat → Bool)
    (direct shared : Nat → F) (fma : Nat → F → F → F) (seed : F)
    (valid : ∀ i, enabled i = true → shared i = direct i) :
    sumRoutes enabled shared fma seed = sumRoutes enabled direct fma seed := by
  unfold sumRoutes
  have step : (fun acc i => if enabled i then fma i (shared i) acc else acc) =
      (fun acc i => if enabled i then fma i (direct i) acc else acc) := by
    funext acc i
    cases h : enabled i <;> simp [h, valid i]
  rw [step]

/-- The workspace stores gate, down, and up matrices for each selected expert. -/
def firstWord (gate down slot : Nat) : Nat := slot * (2 * gate + down)

theorem consecutiveExperts (gate down slot : Nat) :
    firstWord gate down slot + gate + down + gate = firstWord gate down (slot + 1) := by
  simp only [firstWord, Nat.add_mul, Nat.one_mul]
  omega

theorem fitsWorkspace (gate down slot words : Nat) (positive : 0 < 2 * gate + down)
    (resident : slot < words / (2 * gate + down)) :
    firstWord gate down slot + gate + down + gate ≤ words := by
  rw [consecutiveExperts]
  exact (Nat.le_div_iff_mul_le positive).mp resident

/-- A full down row fits between the gate and up matrices of its chosen expert. -/
theorem downRange (gate down slot word : Nat) (valid : word < down) :
    firstWord gate down slot + gate ≤ firstWord gate down slot + gate + word ∧
    firstWord gate down slot + gate + word < firstWord gate down slot + gate + down := by omega

end Server60.RoutedDown
