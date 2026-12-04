----------------------------- MODULE PromptLogits -----------------------------
EXTENDS Sequences
CONSTANTS PrefixMatch, ReuseDraw, IgnoreDraft, IgnoreBudget
\* A complete prompt identifies both the target distribution and its seeded draft rings.
Keys == {<<1, 2>>, <<1, 3>>, <<1, 2, 3>>}
VARIABLES saved, lastDraw, requested, draw, sampledFrom, sampledDraw,
          needsDraft, savedDraft, draftFrom, room, copied
vars == <<saved, lastDraw, requested, draw, sampledFrom, sampledDraw,
          needsDraft, savedDraft, draftFrom, room, copied>>
Init == /\ saved = <<>> /\ lastDraw = 0 /\ requested = <<>>
        /\ draw = 0 /\ sampledFrom = <<>> /\ sampledDraw = 0
        /\ needsDraft = FALSE /\ savedDraft = FALSE /\ draftFrom = <<>>
        /\ room = FALSE /\ copied = FALSE

Request(key, u, draft, enough) ==
    LET hit == saved /= <<>> /\ (~draft \/ savedDraft \/ IgnoreDraft) /\
               (IF PrefixMatch THEN saved = SubSeq(key, 1, Len(saved)) ELSE saved = key)
        save == ~hit /\ (enough \/ IgnoreBudget)
    IN /\ room' = enough /\ copied' = save
       /\ requested' = key /\ draw' = u /\ needsDraft' = draft
       /\ sampledFrom' = IF hit THEN saved ELSE key
       /\ sampledDraw' = IF hit /\ ReuseDraw THEN lastDraw ELSE u
       /\ saved' = IF save THEN key ELSE saved
       /\ savedDraft' = IF save THEN draft ELSE savedDraft
       /\ draftFrom' = IF ~draft THEN <<>> ELSE
                       IF hit THEN (IF savedDraft THEN saved ELSE <<>>) ELSE key
       /\ lastDraw' = u
Next == \E key \in Keys, u \in {0, 1}, draft \in BOOLEAN, enough \in BOOLEAN : Request(key, u, draft, enough)
Spec == Init /\ [][Next]_vars
ExactDistribution == sampledFrom = requested
FreshDraw == sampledDraw = draw
FundedCopy == copied => room
SeededDraft == needsDraft => draftFrom = requested
==============================================================================
