----------------------------- MODULE PromptLogits -----------------------------
EXTENDS Sequences
CONSTANTS PrefixMatch, ReuseDraw
\* Keys include two siblings and a strict extension. Each key identifies its
\* complete KV state and its final distribution. Draw is the new request's draw.
Keys == {<<1, 2>>, <<1, 3>>, <<1, 2, 3>>}
VARIABLES saved, lastDraw, requested, draw, sampledFrom, sampledDraw
vars == <<saved, lastDraw, requested, draw, sampledFrom, sampledDraw>>
Init == /\ saved = <<>> /\ lastDraw = 0 /\ requested = <<>>
        /\ draw = 0 /\ sampledFrom = <<>> /\ sampledDraw = 0

Request(key, u) ==
    LET hit == saved /= <<>> /\
               (IF PrefixMatch THEN saved = SubSeq(key, 1, Len(saved)) ELSE saved = key)
    IN /\ requested' = key /\ draw' = u
       /\ sampledFrom' = IF hit THEN saved ELSE key
       /\ sampledDraw' = IF hit /\ ReuseDraw THEN lastDraw ELSE u
       /\ saved' = IF hit THEN saved ELSE key
       /\ lastDraw' = u
Next == \E key \in Keys, u \in {0, 1} : Request(key, u)
Spec == Init /\ [][Next]_vars
ExactDistribution == sampledFrom = requested
FreshDraw == sampledDraw = draw
==============================================================================
