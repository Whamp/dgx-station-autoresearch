import Reconstruct.Numerics.FloatSemantics

namespace Server60.SelectedValues

/-- CUDA's first 128 entries address the sliding window. A compressed entry
    at t gets a row in its own batch's band, including when sequence slots repeat. -/
def packedRow (batch t : Nat) := batch * 512 + (t - 128)

def translated (ring batch t : Nat) (addr : Int) : Int :=
  if addr < (ring : Int) then addr else ↑(ring + packedRow batch t)

theorem maskAndWindow (ring batch t : Nat) (addr : Int) (h : addr < (ring : Int)) :
    translated ring batch t addr = addr := by
  simp [translated, h]

theorem compressedAddress (ring batch t : Nat) (addr : Int) (h : (ring : Int) ≤ addr) :
    translated ring batch t addr = ↑(ring + packedRow batch t) := by
  unfold translated
  split <;> first | rfl | omega

theorem rowBand (batch t : Nat) (lo : 128 ≤ t) (hi : t < 640) :
    packedRow batch t / 512 = batch ∧ packedRow batch t % 512 + 128 = t := by
  unfold packedRow
  omega

/-- Model the physical gather stores. Compressed row addresses use the original
    sequence slot. The caller's list may contain duplicate rows or repeated slots. -/
def gathered (source : Nat → Nat → Nat → UInt16) (slot : Nat → Nat)
    (selected : Nat → Nat → Nat) (physical col : Nat) : UInt16 :=
  source (slot (physical / 512)) (selected (physical / 512) (physical % 512 + 128)) col

theorem sameSelectedWord (source : Nat → Nat → Nat → UInt16) (slot : Nat → Nat)
    (selected : Nat → Nat → Nat) (ring batch t col : Nat) (lo : 128 ≤ t) (hi : t < 640) :
    gathered source slot selected ((ring + packedRow batch t) - ring) col =
      source (slot batch) (selected batch t) col := by
  have off : ring + packedRow batch t - ring = packedRow batch t := by omega
  obtain ⟨r, p⟩ := rowBand batch t lo hi
  unfold gathered
  rw [off, r, p]

theorem sameAttention {Result : Type} (eval : (Nat → Nat → Option UInt16) → Result)
    (before after : Nat → Nat → Option UInt16) (same : ∀ t c, after t c = before t c) :
    eval after = eval before := congrArg eval (funext fun t => funext (same t))

end Server60.SelectedValues
