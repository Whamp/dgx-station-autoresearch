import Init

namespace Server60.IndexStaging

/-- Each compressor has one scratch slice on the host. Its device array is
    laid out in equal slot strides. A restored prefix fits both arrays. -/
theorem copyBounds {slot slots width used i : Nat}
    (hs : slot < slots) (hu : used ≤ width) (hi : i < used) :
    i < width ∧ slot * width + i < slots * width := by
  have h := Nat.mul_le_mul_right width (Nat.succ_le_of_lt hs)
  rw [Nat.succ_mul] at h
  have hwidth := Nat.lt_of_lt_of_le hi hu
  exact ⟨hwidth, Nat.lt_of_lt_of_le (Nat.add_lt_add_left hwidth _) h⟩

theorem slotsDisjoint {a b width i j : Nat} (hab : a < b) (hi : i < width) :
    a * width + i < b * width + j := by
  have h := Nat.mul_le_mul_right width (Nat.succ_le_of_lt hab)
  rw [Nat.succ_mul] at h
  exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left hi _)
    (Nat.le_trans h (Nat.le_add_right _ _))

/-- Save reads a subrange of the source slot into the host slice at zero.
    Restore can target a different slot. BF16 values are treated as raw bits. -/
def save (device : Nat → UInt16) (slot width : Nat) (i : Nat) := device (slot * width + i)

def restore (device host : Nat → UInt16) (slot width used address : Nat) : UInt16 :=
  if slot * width ≤ address ∧ address < slot * width + used
  then host (address - slot * width)
  else device address

theorem exactSlotRestore (old original : Nat → UInt16)
    {source dest width used i : Nat} (hi : i < used) :
    restore old (save original source width) dest width used (dest * width + i) =
    original (source * width + i) := by
  unfold restore
  rw [ite_eq_left ⟨Nat.le_add_right _ _, Nat.add_lt_add_left hi _⟩,
      Nat.add_sub_cancel_left]
  rfl

theorem otherAddress (old host : Nat → UInt16) {slot width used addr : Nat}
    (outside : addr < slot * width ∨ slot * width + used ≤ addr) :
    restore old host slot width used addr = old addr := by
  unfold restore
  apply ite_eq_right
  intro h
  cases outside with
  | inl lt => exact (Nat.not_le_of_lt lt) h.1
  | inr ge => exact (Nat.not_lt_of_ge ge) h.2

end Server60.IndexStaging
