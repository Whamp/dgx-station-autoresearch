import Init

/-! Decode expert-reuse ring: the plan and copy kernels in
crates/ds-cuda/csrc/ds_gguf_gemm.cu (stage_iq3_decode_plan,
stage_iq3_decode_copy, DsGgufDecodeRingMeta, Iq3DecodePlan).

The plan kernel's thread 0 first marks ring hits, then walks the cold experts
in order. Each miss takes the least recently stamped ring slot this step does
not use, else the next shared-buffer slot, else stays unbuffered and is read
from host memory. The loop stops after 16 copies. The copy kernel then writes
each planned expert's bytes to its destination with a grid-stride loop.

The model follows those loops. Pointers are abstracted to a destination
(Dest.ring slot or Dest.buf index) and a word offset inside it. Expert bytes
are immutable per expert id, so "destination d holds some e" means it holds
expert e's bytes. The bytes field is proof-only: the contents the copy kernel
leaves behind, proved equal to replaying the copy list. -/

namespace Server60.DecodeRing

inductive Dest where
  | ring (slot : Nat)
  | buf (index : Nat)
  deriving DecidableEq

def upd {α β : Type} [DecidableEq α] (f : α → β) (a : α) (b : β) : α → β :=
  fun x => if x = a then b else f x

@[simp] theorem upd_same {α β : Type} [DecidableEq α] (f : α → β) (a : α) (b : β) :
    upd f a b a = b := by simp [upd]

theorem upd_other {α β : Type} [DecidableEq α] (f : α → β) {a x : α} (b : β) (h : x ≠ a) :
    upd f a b x = f x := by simp [upd, h]

/-! ## Slot scans -/

/-- The lowest slot below n that satisfies p: the hit scan
    "for (s = 0; s < ring_slots; ++s) if (owner[s] == id) break". -/
def firstSlot (p : Nat → Bool) : Nat → Option Nat
  | 0 => none
  | n + 1 =>
    match firstSlot p n with
    | some s => some s
    | none => if p n then some n else none

theorem firstSlot_some {p : Nat → Bool} : ∀ {n s : Nat}, firstSlot p n = some s → s < n ∧ p s = true
  | 0, _, h => by simp [firstSlot] at h
  | n + 1, s, h => by
    unfold firstSlot at h
    split at h
    · rename_i t ht
      cases h
      have := firstSlot_some ht
      exact ⟨Nat.lt_succ_of_lt this.1, this.2⟩
    · split at h
      · cases h; exact ⟨Nat.lt_succ_self _, by assumption⟩
      · cases h

theorem firstSlot_exists {p : Nat → Bool} : ∀ {n s : Nat}, s < n → p s = true → ∃ t, firstSlot p n = some t
  | 0, _, hs, _ => absurd hs (Nat.not_lt_zero _)
  | n + 1, s, hs, hp => by
    unfold firstSlot
    split
    · rename_i t _
      exact ⟨t, rfl⟩
    · rename_i hnone
      by_cases hsn : s = n
      · subst hsn; simp [hp]
      · have hlt : s < n := by omega
        obtain ⟨t, ht⟩ := firstSlot_exists (p := p) hlt hp
        rw [ht] at hnone
        cases hnone

/-- The victim scan of the plan kernel: skip slots in the used mask and keep
    the first slot with the smallest stamp ("stamp[s] < stamp[victim]"). -/
def victim (used : Nat → Bool) (stamp : Nat → Nat) : Nat → Option Nat
  | 0 => none
  | n + 1 =>
    if used n then victim used stamp n
    else
      match victim used stamp n with
      | none => some n
      | some w => if stamp n < stamp w then some n else some w

theorem victim_some {used : Nat → Bool} {stamp : Nat → Nat} :
    ∀ {n v : Nat}, victim used stamp n = some v → v < n ∧ used v = false
  | 0, _, h => by simp [victim] at h
  | n + 1, v, h => by
    unfold victim at h
    split at h
    · have := victim_some h; exact ⟨Nat.lt_succ_of_lt this.1, this.2⟩
    · rename_i hu
      split at h
      · cases h; exact ⟨Nat.lt_succ_self _, by simpa using hu⟩
      · rename_i w hw
        split at h
        · cases h; exact ⟨Nat.lt_succ_self _, by simpa using hu⟩
        · cases h; have := victim_some hw; exact ⟨Nat.lt_succ_of_lt this.1, this.2⟩

theorem victim_none {used : Nat → Bool} {stamp : Nat → Nat} :
    ∀ {n : Nat}, victim used stamp n = none → ∀ s, s < n → used s = true
  | 0, _, s, hs => absurd hs (Nat.not_lt_zero _)
  | n + 1, h, s, hs => by
    unfold victim at h
    split at h
    · rename_i hu
      by_cases hsn : s = n
      · subst hsn; exact hu
      · exact victim_none h s (by omega)
    · split at h
      · cases h
      · split at h <;> cases h

/-- The chosen victim is least recently used among the slots this step leaves free. -/
theorem victim_lru {used : Nat → Bool} {stamp : Nat → Nat} :
    ∀ {n v : Nat}, victim used stamp n = some v → ∀ s, s < n → used s = false → stamp v ≤ stamp s
  | 0, _, h, _, _, _ => by simp [victim] at h
  | n + 1, v, h, s, hs, hfree => by
    unfold victim at h
    split at h
    · rename_i hu
      have hsn : s ≠ n := by intro e; subst e; simp [hu] at hfree
      exact victim_lru h s (by omega) hfree
    · split at h
      · rename_i hnone
        cases h
        by_cases hsn : s = n
        · subst hsn; exact Nat.le_refl _
        · have := victim_none hnone s (by omega); simp [this] at hfree
      · rename_i w hw
        split at h
        · rename_i hlt
          cases h
          by_cases hsn : s = n
          · subst hsn; exact Nat.le_refl _
          · have := victim_lru hw s (by omega) hfree; omega
        · rename_i hge
          cases h
          by_cases hsn : s = n
          · subst hsn; omega
          · exact victim_lru hw s (by omega) hfree

/-! ## The plan kernel -/

/-- Kernel limit kDecodePlanMaxCopies. -/
def maxCopies : Nat := 16

structure St where
  owner : Nat → Option Nat
  stamp : Nat → Nat
  used : Nat → Bool
  dst : Nat → Option Dest
  nextBuf : Nat
  copies : List (Nat × Dest)
  bytes : Dest → Option Nat

/-- Replay the copy list in kernel order k = 0 .. n_copy - 1. -/
def applyCopies (contents : Dest → Option Nat) (copies : List (Nat × Dest)) : Dest → Option Nat :=
  copies.foldl (fun c x => upd c x.2 (some x.1)) contents

/-- Phase one: ring hits keep their slot, refresh its stamp and mark it used. -/
def start (slots now : Nat) (owner : Nat → Option Nat) (stamp : Nat → Nat)
    (contents : Dest → Option Nat) (cold : List Nat) : St where
  owner := owner
  stamp := fun s => if s < slots ∧ cold.any (fun e => owner s == some e) then now else stamp s
  used := fun s => decide (s < slots) && cold.any (fun e => owner s == some e)
  dst := fun e => if e ∈ cold then (firstSlot (fun s => owner s == some e) slots).map Dest.ring else none
  nextBuf := 0
  copies := []
  bytes := contents

/-- Phase two, one cold expert: the body of the miss loop. -/
def missStep (slots cap now : Nat) (st : St) (e : Nat) : St :=
  if (st.dst e).isSome || decide (maxCopies ≤ st.copies.length) then st
  else
    match victim st.used st.stamp slots with
    | some v =>
      { owner := upd st.owner v (some e)
        stamp := upd st.stamp v now
        used := upd st.used v true
        dst := upd st.dst e (some (.ring v))
        nextBuf := st.nextBuf
        copies := st.copies ++ [(e, .ring v)]
        bytes := upd st.bytes (.ring v) (some e) }
    | none =>
      if st.nextBuf < cap then
        { st with
          dst := upd st.dst e (some (.buf st.nextBuf))
          nextBuf := st.nextBuf + 1
          copies := st.copies ++ [(e, .buf st.nextBuf)]
          bytes := upd st.bytes (.buf st.nextBuf) (some e) }
      else st

def plan (slots cap now : Nat) (owner : Nat → Option Nat) (stamp : Nat → Nat)
    (contents : Dest → Option Nat) (cold : List Nat) : St :=
  cold.foldl (missStep slots cap now) (start slots now owner stamp contents cold)

/-! ## Invariant of the miss loop -/

structure Inv (slots cap : Nat) (owner0 : Nat → Option Nat) (contents : Dest → Option Nat)
    (cold : List Nat) (st : St) : Prop where
  reads : ∀ e d, st.dst e = some d → st.bytes d = some e
  slotMeta : ∀ s e, s < slots → st.owner s = some e → st.bytes (.ring s) = some e
  dist : ∀ s t e, s < slots → t < slots → st.owner s = some e → st.owner t = some e → s = t
  unused : ∀ s e, s < slots → st.used s = false → st.dst e ≠ some (.ring s)
  ringLt : ∀ e s, st.dst e = some (.ring s) → s < slots
  bufLt : ∀ e b, st.dst e = some (.buf b) → b < st.nextBuf
  owned : ∀ t e, t < slots → st.owner t = some e → e ∈ cold → st.dst e = some (.ring t)
  hits : ∀ e t, e ∈ cold → t < slots → owner0 t = some e → st.dst e = some (.ring t)
  copiesDst : ∀ e d, (e, d) ∈ st.copies → st.dst e = some d
  copiesFresh : (st.copies.map Prod.snd).Nodup
  misses : ∀ e d, (e, d) ∈ st.copies → ∀ t, t < slots → owner0 t ≠ some e
  capOk : st.nextBuf ≤ cap
  countOk : st.copies.length ≤ maxCopies
  replay : st.bytes = applyCopies contents st.copies

theorem applyCopies_append (c : Dest → Option Nat) (l : List (Nat × Dest)) (x : Nat × Dest) :
    applyCopies c (l ++ [x]) = upd (applyCopies c l) x.2 (some x.1) := by
  simp [applyCopies, List.foldl_append]

theorem start_inv {slots now : Nat} {cap : Nat} {owner : Nat → Option Nat} {stamp : Nat → Nat}
    {contents : Dest → Option Nat} {cold : List Nat}
    (hdist : ∀ s t e, s < slots → t < slots → owner s = some e → owner t = some e → s = t)
    (hmeta : ∀ s e, s < slots → owner s = some e → contents (.ring s) = some e) :
    Inv slots cap owner contents cold (start slots now owner stamp contents cold) := by
  have hdst : ∀ e d, (start slots now owner stamp contents cold).dst e = some d →
      e ∈ cold ∧ ∃ s, d = .ring s ∧ s < slots ∧ owner s = some e := by
    intro e d h
    simp only [start] at h
    split at h
    · rename_i hc
      cases hf : firstSlot (fun s => owner s == some e) slots with
      | none => rw [hf] at h; cases h
      | some s =>
        rw [hf] at h; cases h
        have := firstSlot_some hf
        exact ⟨hc, s, rfl, this.1, by simpa using this.2⟩
    · cases h
  have hhit : ∀ e t, e ∈ cold → t < slots → owner t = some e →
      (start slots now owner stamp contents cold).dst e = some (.ring t) := by
    intro e t hc ht ho
    obtain ⟨u, hu⟩ := firstSlot_exists (p := fun s => owner s == some e) ht (by simp [ho])
    have := firstSlot_some hu
    have hut : u = t := hdist u t e this.1 ht (by simpa using this.2) ho
    subst hut
    simp [start, hc, hu]
  refine
    { reads := ?_, slotMeta := ?_, dist := hdist, unused := ?_, ringLt := ?_, bufLt := ?_,
      owned := ?_, hits := hhit, copiesDst := ?_, copiesFresh := ?_, misses := ?_,
      capOk := ?_, countOk := ?_, replay := ?_ }
  · intro e d h
    obtain ⟨_, s, rfl, hs, ho⟩ := hdst e d h
    exact hmeta s e hs ho
  · exact hmeta
  · intro s e hs hu h
    obtain ⟨hc, s', hd, _, ho⟩ := hdst e _ h
    cases hd
    simp only [start] at hu
    have : cold.any (fun e => owner s == some e) = true := List.any_eq_true.mpr ⟨e, hc, by simp [ho]⟩
    simp [hs, this] at hu
  · intro e s h
    obtain ⟨_, s', hd, hs, _⟩ := hdst e _ h
    cases hd; exact hs
  · intro e b h
    obtain ⟨_, s', hd, _, _⟩ := hdst e _ h
    cases hd
  · intro t e ht ho hc
    exact hhit e t hc ht ho
  · intro e d h; simp [start] at h
  · simp [start]
  · intro e d h; simp [start] at h
  · simp [start]
  · simp [start, maxCopies]
  · simp [start, applyCopies]

theorem missStep_inv {slots cap now : Nat} {owner0 : Nat → Option Nat}
    {contents : Dest → Option Nat} {cold : List Nat} {st : St} {e : Nat}
    (he : e ∈ cold) (h : Inv slots cap owner0 contents cold st) :
    Inv slots cap owner0 contents cold (missStep slots cap now st e) := by
  unfold missStep
  split
  · exact h
  · rename_i hskip
    simp only [Bool.or_eq_true, decide_eq_true_eq, not_or] at hskip
    obtain ⟨hnone, hcount⟩ := hskip
    have hdn : st.dst e = none := by
      cases hd : st.dst e with
      | none => rfl
      | some _ => rw [hd] at hnone; simp at hnone
    have hnotowned : ∀ t, t < slots → st.owner t ≠ some e := by
      intro t ht ho
      have := h.owned t e ht ho he
      rw [hdn] at this; cases this
    have hmiss : ∀ t, t < slots → owner0 t ≠ some e := by
      intro t ht ho
      have := h.hits e t he ht ho
      rw [hdn] at this; cases this
    have hcount' : st.copies.length + 1 ≤ maxCopies := by omega
    split
    · -- ring victim
      rename_i v hv
      obtain ⟨hvlt, hvfree⟩ := victim_some hv
      have hnot_v : ∀ x, st.dst x ≠ some (.ring v) := fun x => h.unused v x hvlt hvfree
      have hcopy_v : ∀ x, (x, Dest.ring v) ∉ st.copies := fun x hx => hnot_v x (h.copiesDst x _ hx)
      refine
        { reads := ?_, slotMeta := ?_, dist := ?_, unused := ?_, ringLt := ?_, bufLt := ?_,
          owned := ?_, hits := ?_, copiesDst := ?_, copiesFresh := ?_, misses := ?_,
          capOk := h.capOk, countOk := ?_, replay := ?_ }
      · intro x d hx
        simp only at hx ⊢
        by_cases hxe : x = e
        · subst hxe; simp at hx; subst hx; simp
        · rw [upd_other _ _ hxe] at hx
          have hd : d ≠ .ring v := by intro hd; subst hd; exact hnot_v x hx
          rw [upd_other _ _ hd]; exact h.reads x d hx
      · intro s x hs hx
        simp only at hx ⊢
        by_cases hsv : s = v
        · subst hsv; simp at hx; subst hx; simp
        · rw [upd_other _ _ hsv] at hx
          rw [upd_other _ _ (by intro h'; cases h'; exact hsv rfl)]
          exact h.slotMeta s x hs hx
      · intro s t x hs ht hsx htx
        simp only at hsx htx
        by_cases hsv : s = v <;> by_cases htv : t = v
        · rw [hsv, htv]
        · subst hsv; simp at hsx; subst hsx
          rw [upd_other _ _ htv] at htx; exact absurd htx (hnotowned t ht)
        · subst htv; simp at htx; subst htx
          rw [upd_other _ _ hsv] at hsx; exact absurd hsx (hnotowned s hs)
        · rw [upd_other _ _ hsv] at hsx; rw [upd_other _ _ htv] at htx
          exact h.dist s t x hs ht hsx htx
      · intro s x hs hu
        simp only at hu ⊢
        have hsv : s ≠ v := by intro hsv; subst hsv; simp at hu
        rw [upd_other _ _ hsv] at hu
        by_cases hxe : x = e
        · subst hxe; simp; intro h'; exact hsv h'.symm
        · rw [upd_other _ _ hxe]; exact h.unused s x hs hu
      · intro x s hx
        simp only at hx
        by_cases hxe : x = e
        · subst hxe; simp at hx; subst hx; exact hvlt
        · rw [upd_other _ _ hxe] at hx; exact h.ringLt x s hx
      · intro x b hx
        simp only at hx ⊢
        by_cases hxe : x = e
        · subst hxe; simp at hx
        · rw [upd_other _ _ hxe] at hx; exact h.bufLt x b hx
      · intro t x ht hx hc
        simp only at hx ⊢
        by_cases htv : t = v
        · subst htv; simp at hx; subst hx; simp
        · rw [upd_other _ _ htv] at hx
          have hxe : x ≠ e := by intro hxe; subst hxe; exact hnotowned t ht hx
          rw [upd_other _ _ hxe]; exact h.owned t x ht hx hc
      · intro x t hc ht ho
        simp only
        have hxe : x ≠ e := by intro hxe; subst hxe; exact hmiss t ht ho
        rw [upd_other _ _ hxe]; exact h.hits x t hc ht ho
      · intro x d hx
        simp only [List.mem_append, List.mem_singleton] at hx ⊢
        rcases hx with hx | hx
        · have hxe : x ≠ e := by
            intro hxe; subst hxe; have := h.copiesDst _ _ hx; rw [hdn] at this; cases this
          rw [upd_other _ _ hxe]; exact h.copiesDst x d hx
        · cases hx; simp
      · simp only [List.map_append, List.map_cons, List.map_nil]
        rw [List.nodup_append]
        refine ⟨h.copiesFresh, (List.nodup_cons.mpr ⟨by simp, List.nodup_nil⟩), ?_⟩
        intro a ha b hb
        simp at hb; subst hb
        intro hab; subst hab
        obtain ⟨⟨x, d⟩, hx, hd⟩ := List.mem_map.mp ha
        simp at hd; subst hd
        exact hcopy_v x hx
      · intro x d hx
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | hx
        · exact h.misses x d hx
        · cases hx; exact hmiss
      · simp only [List.length_append, List.length_singleton]; exact hcount'
      · simp only; rw [applyCopies_append, ← h.replay]
    · -- no free ring slot
      split
      · rename_i hcap
        have hnot_b : ∀ x, st.dst x ≠ some (.buf st.nextBuf) := by
          intro x hx; have := h.bufLt x _ hx; omega
        have hcopy_b : ∀ x, (x, Dest.buf st.nextBuf) ∉ st.copies :=
          fun x hx => hnot_b x (h.copiesDst x _ hx)
        refine
          { reads := ?_, slotMeta := ?_, dist := h.dist, unused := ?_, ringLt := ?_, bufLt := ?_,
            owned := ?_, hits := ?_, copiesDst := ?_, copiesFresh := ?_, misses := ?_,
            capOk := ?_, countOk := ?_, replay := ?_ }
        · intro x d hx
          simp only at hx ⊢
          by_cases hxe : x = e
          · subst hxe; simp at hx; subst hx; simp
          · rw [upd_other _ _ hxe] at hx
            have hd : d ≠ .buf st.nextBuf := by intro hd; subst hd; exact hnot_b x hx
            rw [upd_other _ _ hd]; exact h.reads x d hx
        · intro s x hs hx
          simp only at hx ⊢
          rw [upd_other _ _ (by intro h'; cases h')]; exact h.slotMeta s x hs hx
        · intro s x hs hu
          simp only at hu ⊢
          by_cases hxe : x = e
          · subst hxe; simp
          · rw [upd_other _ _ hxe]; exact h.unused s x hs hu
        · intro x s hx
          simp only at hx
          by_cases hxe : x = e
          · subst hxe; simp at hx
          · rw [upd_other _ _ hxe] at hx; exact h.ringLt x s hx
        · intro x b hx
          simp only at hx ⊢
          by_cases hxe : x = e
          · subst hxe; simp at hx; omega
          · rw [upd_other _ _ hxe] at hx; have := h.bufLt x b hx; omega
        · intro t x ht hx hc
          simp only at hx ⊢
          have hxe : x ≠ e := by intro hxe; subst hxe; exact hnotowned t ht hx
          rw [upd_other _ _ hxe]; exact h.owned t x ht hx hc
        · intro x t hc ht ho
          simp only
          have hxe : x ≠ e := by intro hxe; subst hxe; exact hmiss t ht ho
          rw [upd_other _ _ hxe]; exact h.hits x t hc ht ho
        · intro x d hx
          simp only [List.mem_append, List.mem_singleton] at hx ⊢
          rcases hx with hx | hx
          · have hxe : x ≠ e := by
              intro hxe; subst hxe; have := h.copiesDst _ _ hx; rw [hdn] at this; cases this
            rw [upd_other _ _ hxe]; exact h.copiesDst x d hx
          · cases hx; simp
        · simp only [List.map_append, List.map_cons, List.map_nil]
          rw [List.nodup_append]
          refine ⟨h.copiesFresh, (List.nodup_cons.mpr ⟨by simp, List.nodup_nil⟩), ?_⟩
          intro a ha b hb
          simp at hb; subst hb
          intro hab; subst hab
          obtain ⟨⟨x, d⟩, hx, hd⟩ := List.mem_map.mp ha
          simp at hd; subst hd
          exact hcopy_b x hx
        · intro x d hx
          simp only [List.mem_append, List.mem_singleton] at hx
          rcases hx with hx | hx
          · exact h.misses x d hx
          · cases hx; exact hmiss
        · simp only; omega
        · simp only [List.length_append, List.length_singleton]; exact hcount'
        · simp only; rw [applyCopies_append, ← h.replay]
      · exact h

theorem fold_inv {slots cap now : Nat} {owner0 : Nat → Option Nat}
    {contents : Dest → Option Nat} {cold : List Nat} :
    ∀ (rest : List Nat) (st : St), (∀ e ∈ rest, e ∈ cold) →
      Inv slots cap owner0 contents cold st →
      Inv slots cap owner0 contents cold (rest.foldl (missStep slots cap now) st)
  | [], _, _, h => h
  | e :: rest, st, hsub, h => by
    simp only [List.foldl_cons]
    exact fold_inv rest _ (fun x hx => hsub x (List.mem_cons_of_mem _ hx))
      (missStep_inv (hsub e List.mem_cons_self) h)

theorem plan_inv {slots cap now : Nat} {owner : Nat → Option Nat} {stamp : Nat → Nat}
    {contents : Dest → Option Nat} {cold : List Nat}
    (hdist : ∀ s t e, s < slots → t < slots → owner s = some e → owner t = some e → s = t)
    (hmeta : ∀ s e, s < slots → owner s = some e → contents (.ring s) = some e) :
    Inv slots cap owner contents cold (plan slots cap now owner stamp contents cold) :=
  fold_inv cold _ (fun _ h => h) (start_inv hdist hmeta)

/-! ## What the kernels guarantee

Preconditions, carried from step to step by planKeepsMetadata and
planKeepsOwnersDistinct: ring owners are distinct and each owned slot holds its
owner's bytes. init_decode_rings sets every owner to -1, so both hold before
the first step (initialRing). The stream order that makes each step see the
previous step's copies, and keeps a copy from overwriting a slot that is still
being read, is checked separately in specs/GgufDecodeRing.tla. -/

section Guarantees
variable {slots cap now : Nat} {owner : Nat → Option Nat} {stamp : Nat → Nat}
  {contents : Dest → Option Nat} {cold : List Nat}
  (hdist : ∀ s t e, s < slots → t < slots → owner s = some e → owner t = some e → s = t)
  (hmeta : ∀ s e, s < slots → owner s = some e → contents (.ring s) = some e)
include hdist hmeta

/-- After the copy kernel, every staged expert's pointer table entry points at
    that expert's bytes. An unstaged cold expert keeps its host pointer. -/
theorem planReadsOwnBytes (e : Nat) (d : Dest)
    (h : (plan slots cap now owner stamp contents cold).dst e = some d) :
    applyCopies contents (plan slots cap now owner stamp contents cold).copies d = some e := by
  have i := plan_inv (cap := cap) (now := now) (stamp := stamp) (cold := cold) hdist hmeta
  rw [← i.replay]; exact i.reads e d h

/-- Ring metadata still matches slot bytes after the step, so a later hit is never stale. -/
theorem planKeepsMetadata (s e : Nat) (hs : s < slots)
    (h : (plan slots cap now owner stamp contents cold).owner s = some e) :
    applyCopies contents (plan slots cap now owner stamp contents cold).copies (.ring s) = some e := by
  have i := plan_inv (cap := cap) (now := now) (stamp := stamp) (cold := cold) hdist hmeta
  rw [← i.replay]; exact i.slotMeta s e hs h

theorem planKeepsOwnersDistinct (s t e : Nat) (hs : s < slots) (ht : t < slots)
    (h1 : (plan slots cap now owner stamp contents cold).owner s = some e)
    (h2 : (plan slots cap now owner stamp contents cold).owner t = some e) : s = t :=
  (plan_inv (cap := cap) (now := now) (stamp := stamp) (cold := cold) hdist hmeta).dist s t e hs ht h1 h2

/-- Two routed experts never share a destination in one step. -/
theorem planDestinationsDistinct (e e' : Nat) (d : Dest)
    (h1 : (plan slots cap now owner stamp contents cold).dst e = some d)
    (h2 : (plan slots cap now owner stamp contents cold).dst e' = some d) : e = e' := by
  have i := plan_inv (cap := cap) (now := now) (stamp := stamp) (cold := cold) hdist hmeta
  have r1 := i.reads e d h1
  rw [i.reads e' d h2] at r1
  cases r1; rfl

/-- The copy list targets distinct destinations, so the 16 CTAs of the copy
    kernel never write one word for two copies, whatever order they run in. -/
theorem planCopiesDisjoint :
    ((plan slots cap now owner stamp contents cold).copies.map Prod.snd).Nodup :=
  (plan_inv (cap := cap) (now := now) (stamp := stamp) (cold := cold) hdist hmeta).copiesFresh

/-- A ring hit costs no copy. -/
theorem planHitNotCopied (e t : Nat) (d : Dest) (ht : t < slots) (ho : owner t = some e)
    (hc : (e, d) ∈ (plan slots cap now owner stamp contents cold).copies) : False :=
  (plan_inv (cap := cap) (now := now) (stamp := stamp) (cold := cold) hdist hmeta).misses e d hc t ht ho

/-- A hit is served from the slot that already holds it. -/
theorem planHitStays (e t : Nat) (hc : e ∈ cold) (ht : t < slots) (ho : owner t = some e) :
    (plan slots cap now owner stamp contents cold).dst e = some (.ring t) :=
  (plan_inv (cap := cap) (now := now) (stamp := stamp) (cold := cold) hdist hmeta).hits e t hc ht ho

/-- Plan bounds: at most 16 copies, ring slots below ring_slots, buffer slots below capacity. -/
theorem planBounds :
    (plan slots cap now owner stamp contents cold).copies.length ≤ maxCopies ∧
    (∀ e s, (plan slots cap now owner stamp contents cold).dst e = some (.ring s) → s < slots) ∧
    (∀ e b, (plan slots cap now owner stamp contents cold).dst e = some (.buf b) → b < cap) := by
  have i := plan_inv (cap := cap) (now := now) (stamp := stamp) (cold := cold) hdist hmeta
  refine ⟨i.countOk, i.ringLt, fun e b h => ?_⟩
  have := i.bufLt e b h; have := i.capOk; omega

end Guarantees

/-- Initialized rings: every owner is -1, so both preconditions hold. -/
theorem initialRing (slots : Nat) (contents : Dest → Option Nat) :
    (∀ s t e, s < slots → t < slots → (fun _ => none : Nat → Option Nat) s = some e →
      (fun _ => none : Nat → Option Nat) t = some e → s = t) ∧
    (∀ s e, s < slots → (fun _ => none : Nat → Option Nat) s = some e →
      contents (.ring s) = some e) := by
  constructor <;> intros <;> simp_all

/-! ## Replaying the copy list does not depend on order -/

theorem applyCopies_absent (c : Dest → Option Nat) :
    ∀ (l : List (Nat × Dest)) (d : Dest), (∀ e, (e, d) ∉ l) → applyCopies c l d = c d
  | [], _, _ => rfl
  | x :: l, d, h => by
    simp only [applyCopies, List.foldl_cons]
    have hx : x.2 ≠ d := by
      intro hx; apply h x.1; rw [← hx]; exact List.mem_cons_self
    have := applyCopies_absent (upd c x.2 (some x.1)) l d
      (fun e he => h e (List.mem_cons_of_mem _ he))
    simp only [applyCopies] at this
    rw [this, upd_other _ _ (Ne.symm hx)]

/-- With distinct destinations, each destination ends with the bytes of the one
    copy that targets it. This holds for any interleaving of the copies. -/
theorem applyCopies_present (c : Dest → Option Nat) :
    ∀ (l : List (Nat × Dest)) (e : Nat) (d : Dest),
      (l.map Prod.snd).Nodup → (e, d) ∈ l → applyCopies c l d = some e
  | [], _, _, _, h => by cases h
  | x :: l, e, d, hn, h => by
    simp only [applyCopies, List.foldl_cons]
    rw [List.map_cons, List.nodup_cons] at hn
    rcases List.mem_cons.mp h with h | h
    · subst h
      have := applyCopies_absent (upd c d (some e)) l d (fun e' he' =>
        hn.1 (List.mem_map.mpr ⟨(e', d), he', rfl⟩))
      simp only [applyCopies] at this
      rw [this]; simp
    · exact applyCopies_present _ l e d hn.2 h

/-! ## The copy kernel's addressing -/

/-- stage_iq3_decode_copy runs 16 CTAs of 256 threads; every thread strides by 4096 words. -/
def copyStride : Nat := 16 * 256

/-- Word i of each tensor is written by thread i % 4096 on loop pass i / 4096,
    and by no other (thread, pass) pair. -/
theorem gridStrideOnce (i : Nat) :
    i % copyStride < copyStride ∧ i % copyStride + i / copyStride * copyStride = i ∧
    ∀ t j, t < copyStride → t + j * copyStride = i → t = i % copyStride ∧ j = i / copyStride := by
  unfold copyStride
  exact ⟨by omega, by omega, fun t j ht h => ⟨by omega, by omega⟩⟩

/-- One staged expert spans 2 * gate + down 16-byte words: w1 at 0, w2 at gate,
    w3 at gate + down. The plan kernel writes these offsets into the pointer
    table; the copy kernel writes to the same offsets. -/
def planW1 (base _gate _down : Nat) := base
def planW2 (base gate _down : Nat) := base + gate
def planW3 (base gate down : Nat) := base + gate + down
def copyW1 (base _gate _down : Nat) := base
def copyW2 (base gate down : Nat) := copyW1 base gate down + gate
def copyW3 (base gate down : Nat) := copyW2 base gate down + down

theorem pointersMatchCopy (base gate down : Nat) :
    planW1 base gate down = copyW1 base gate down ∧
    planW2 base gate down = copyW2 base gate down ∧
    planW3 base gate down = copyW3 base gate down := ⟨rfl, rfl, rfl⟩

/-- The three tensors tile the expert's words without overlap. -/
theorem tensorsTile (gate down i : Nat) (hi : i < 2 * gate + down) :
    i < gate ∨ (gate ≤ i ∧ i < gate + down) ∨ (gate + down ≤ i ∧ i < gate + down + gate) := by
  omega

/-- Ring slot s and buffer slot b start at s * words from their base.
    Distinct slots never overlap. -/
theorem slotsDisjoint {a b words i j : Nat} (hab : a < b) (hi : i < words) :
    a * words + i < b * words + j := by
  have h := Nat.mul_le_mul_right words (Nat.succ_le_of_lt hab)
  rw [Nat.succ_mul] at h
  exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left hi _) (Nat.le_trans h (Nat.le_add_right _ _))

/-! ## Sizes for every Maya-S expert format -/

/-- 5120 × 2304 weights in 256-value blocks. -/
def blocks : Nat := 5120 * 2304 / 256
/-- GGUF block bytes (block_bytes): IQ2_XXS 66, IQ2_S 82, IQ3_XXS 98, IQ3_S 110. -/
def gateWords (w13 : Nat) : Nat := blocks * w13 / 16
def downWords (w2 : Nat) : Nat := blocks * w2 / 16
/-- kDecodeRingSlotBytes. -/
def ringSlotBytes : Nat := blocks * (2 * 82 + 110)

/-- Each tensor is a whole number of 16-byte words, and every IQ2/IQ3 format
    pair fits one ring slot. -/
theorem expertFitsSlot :
    ∀ w13 ∈ [66, 82], ∀ w2 ∈ [98, 110],
      blocks * w13 % 16 = 0 ∧ blocks * w2 % 16 = 0 ∧
      (2 * gateWords w13 + downWords w2) * 16 ≤ ringSlotBytes := by
  decide

/-- The ring layer is 256 + ring_slots * kDecodeRingSlotBytes bytes. Slot s
    starts at byte 256 + s * expert_bytes, so every slot below ring_slots
    ends inside the layer. -/
theorem ringSlotInLayer {slots s expertBytes i : Nat} (hs : s < slots)
    (hfit : expertBytes ≤ ringSlotBytes) (hi : i < expertBytes) :
    256 + s * expertBytes + i < 256 + slots * ringSlotBytes := by
  have h1 : s * expertBytes + i < (s + 1) * expertBytes := by rw [Nat.succ_mul]; omega
  have h2 : (s + 1) * expertBytes ≤ slots * ringSlotBytes :=
    Nat.mul_le_mul (Nat.succ_le_of_lt hs) hfit
  omega

/-- The shared buffer holds capacity = (staging - header - plan) / expert_bytes
    experts, so buffer slot b below capacity ends inside the staging scratch. -/
theorem bufferInStaging {avail expertBytes b i : Nat} (hb : b < avail / expertBytes)
    (hi : i < expertBytes) : b * expertBytes + i < avail := by
  have hpos : 0 < expertBytes := Nat.lt_of_le_of_lt (Nat.zero_le _) hi
  have h1 : (b + 1) * expertBytes ≤ avail :=
    (Nat.le_div_iff_mul_le hpos).mp (Nat.succ_le_of_lt hb)
  rw [Nat.succ_mul] at h1
  omega

/-! ## Mutation: drop the used-this-step mask

Without the mask, a miss can evict the slot a hit of the same step reads. With
one ring slot holding expert 1, no buffer, and cold experts [1, 2], expert 2
overwrites slot 0 while expert 1's pointer still targets it. -/

def missStepNoMask (slots _cap now : Nat) (st : St) (e : Nat) : St :=
  if (st.dst e).isSome || decide (maxCopies ≤ st.copies.length) then st
  else
    match victim (fun _ => false) st.stamp slots with
    | some v =>
      { owner := upd st.owner v (some e)
        stamp := upd st.stamp v now
        used := upd st.used v true
        dst := upd st.dst e (some (.ring v))
        nextBuf := st.nextBuf
        copies := st.copies ++ [(e, .ring v)]
        bytes := upd st.bytes (.ring v) (some e) }
    | none => st

def exampleOwner : Nat → Option Nat := fun s => if s = 0 then some 1 else none
def exampleContents : Dest → Option Nat := fun d => if d = .ring 0 then some 1 else none

theorem noMaskReadsWrongExpert :
    let p := [1, 2].foldl (missStepNoMask 1 0 1) (start 1 1 exampleOwner (fun _ => 0) exampleContents [1, 2])
    p.dst 1 = some (.ring 0) ∧ applyCopies exampleContents p.copies (.ring 0) = some 2 := by
  decide

theorem maskedPlanReadsRightExpert :
    let p := plan 1 0 1 exampleOwner (fun _ => 0) exampleContents [1, 2]
    p.dst 1 = some (.ring 0) ∧ applyCopies exampleContents p.copies (.ring 0) = some 1 ∧ p.dst 2 = none := by
  decide

end Server60.DecodeRing
