import Reconstruct.Numerics.FloatSemantics

namespace Server60.IndexTopK

/-- Output positions assigned before the current input position. -/
def emitted (above tied quota : Nat) : Nat := above + min tied quota

/-- The CUDA block adds at most 2048 pairs of one-bit predicates per tile.
    The low half counts strictly greater keys and the high half counts ties. -/
theorem packedTile (above tied : Nat) (h : above + tied ≤ 2048) :
    (above + tied * 65536) % 65536 = above ∧
    (above + tied * 65536) / 65536 = tied ∧
    above + tied * 65536 < 4294967296 := by omega

theorem addPacked (a t a' t' : Nat) :
    (a + t * 65536) + (a' + t' * 65536) = (a + a') + (t + t') * 65536 := by omega

/-- At each radix digit the one-based rank stays inside its chosen bucket. -/
theorem nextRank (higher bucket rank : Nat) (lo : higher < rank)
    (hi : rank ≤ higher + bucket) : 0 < rank - higher ∧ rank - higher ≤ bucket := by omega

/-- Traversing keys in source order gives a new output index exactly for a
    higher key or one of the first quota ties. Thus compaction is stable. -/
theorem step (cut key above tied quota : Nat) :
    emitted (above + (if cut < key then 1 else 0))
            (tied + (if key = cut then 1 else 0)) quota =
    emitted above tied quota + (if cut < key ∨ (key = cut ∧ tied < quota) then 1 else 0) := by
  unfold emitted
  split_ifs <;> omega

/-- The exact cutoff has fewer than K strictly higher keys and enough ties
    to fill the remaining places. Every output lies among the first K. -/
theorem prefixBound (higher k above tied : Nat) (h : higher < k)
    (ap : above ≤ higher) :
    emitted above tied (k - higher) ≤ k := by
  unfold emitted
  omega

theorem finalCount (higher equal k : Nat) (h : higher < k) (fill : k ≤ higher + equal) :
    emitted higher equal (k - higher) = k := by
  unfold emitted
  omega

end Server60.IndexTopK
