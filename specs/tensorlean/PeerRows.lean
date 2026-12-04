import Reconstruct.Numerics.FloatSemantics

namespace Server60.PeerRows

/-- The device that holds the upper half starts at this byte of the GGUF matrix.
    Both branches use the original row order and full row width. -/
def firstByte (half width row : Nat) : Nat :=
  if row < half then row * width else half * width + (row - half) * width

theorem sameRowBytes (half width row byte : Nat) :
    firstByte half width row + byte = row * width + byte := by
  unfold firstByte
  split
  · rfl
  · rename_i h
    rw [← Nat.add_mul]
    have rows : half + (row - half) = row := by omega
    rw [rows]

/-- Every output is written once; the local index always fits its half. -/
theorem gatheredRow (half row : Nat) (valid : row < 2 * half) :
    (row < half ∧ ¬ half ≤ row) ∨
    (half ≤ row ∧ row - half < half ∧ half + (row - half) = row) := by omega

/-- The same evaluator reads identical GGUF bytes and the same BF16 input row.
    It may include any intermediate FP32 rounding, signed zero, or overflow. -/
theorem sameOutputBits {Input : Type} (storage : Nat → UInt8) (x : Input)
    (eval : (Nat → UInt8) → Input → UInt16) (half width row : Nat) :
    eval (fun i => storage (firstByte half width row + i)) x =
    eval (fun i => storage (row * width + i)) x := by
  simp only [sameRowBytes]

end Server60.PeerRows
