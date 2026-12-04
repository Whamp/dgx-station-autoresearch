import Reconstruct.Numerics.FloatSemantics

namespace Server60.HeadShards

/-- The owner scores the first quarter of the vocabulary and peer GPUs 0, 1 and 2
    score the remaining quarters. CUDA returns each complete FP32 row to its token. -/
abbrev width : Nat := 32320
abbrev vocab : Nat := 129280

theorem partition (row : Nat) (valid : row < vocab) :
    row / width < 4 ∧ row % width < width ∧
    row / width * width + row % width = row := by
  dsimp [width, vocab] at *
  omega

theorem uniqueWriter {a b i j : Nat} (hi : i < width) (hj : j < width)
    (same : a * width + i = b * width + j) : a = b ∧ i = j := by
  dsimp [width] at *
  omega

theorem outputAddress (token shard localRow : Nat) (s : shard < 4) (r : localRow < width) :
    token * vocab ≤ token * vocab + shard * width + localRow ∧
    token * vocab + shard * width + localRow < (token + 1) * vocab := by
  dsimp [width, vocab] at *
  omega

/-- The addressing identity is independent of the quant block size and FP32 evaluator. -/
theorem exactLogit {Hidden : Type} (evaluate : (Nat → UInt8) → Hidden → UInt32)
    (matrix : Nat → UInt8) (input : Nat → Hidden) (stride token shard localRow : Nat) :
    evaluate (fun byte => matrix (shard * width * stride + localRow * stride + byte)) (input token) =
    evaluate (fun byte => matrix ((shard * width + localRow) * stride + byte)) (input token) := by
  rw [Nat.add_mul]

end Server60.HeadShards
