import Init

namespace Server60.PromptLookup

/-- The target predicts each row conditioned on the original history and
    the previously verified draft prefix. Emit its prediction at the first
    mismatch and at the end of the selected window. -/
def verify (target : List Nat → Nat) (history : List Nat) : List Nat → List Nat
  | [] => [target history]
  | draft :: tail =>
    let actual := target history
    if actual = draft then actual :: verify target (history ++ [actual]) tail
    else [actual]

def scalar (target : List Nat → Nat) (history : List Nat) : Nat → List Nat
  | 0 => []
  | n + 1 => let actual := target history
             actual :: scalar target (history ++ [actual]) n

theorem exactPrefix (target : List Nat → Nat) (history drafts : List Nat) :
    verify target history drafts = scalar target history (verify target history drafts).length := by
  induction drafts generalizing history with
  | nil => rfl
  | cons draft tail ih =>
    by_cases h : target history = draft
    · have step : verify target history (draft :: tail) =
          target history :: verify target (history ++ [target history]) tail := by
        rw [verify]
        simp only [h, ↓reduceIte]
      rw [step, List.length_cons, scalar]
      exact congrArg (List.cons (target history)) (ih (history ++ [target history]))
    · have step : verify target history (draft :: tail) = [target history] := by
        rw [verify]
        simp only [h, ↓reduceIte]
      rw [step]
      rfl

/-- Proposals may come from any earlier passage, even one that no longer
    applies. If the target checks each position against the accepted prefix,
    its emitted tokens agree with scalar greedy decoding. -/
theorem copiedPrompt (target : List Nat → Nat) (history prompt : List Nat)
    (start width : Nat) :
    verify target history ((prompt.drop start).take width) =
      scalar target history (verify target history ((prompt.drop start).take width)).length :=
  exactPrefix target history ((prompt.drop start).take width)

end Server60.PromptLookup
