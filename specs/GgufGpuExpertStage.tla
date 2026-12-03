---- MODULE GgufGpuExpertStage ----
EXTENDS Naturals

CONSTANTS Layers, OrderCopy, OrderReuse
VARIABLES routed, staged, gate, down
vars == <<routed, staged, gate, down>>

Init == /\ routed = 0 /\ staged = 0 /\ gate = 0 /\ down = 0

\* Route bucketing writes the slot list and the fallback pointer table.
Bucket ==
    /\ routed < Layers
    /\ ~OrderReuse \/ routed = down
    /\ routed' = routed + 1
    /\ UNCHANGED <<staged, gate, down>>

\* The next kernel completes all packed writes and updates the effective table.
Stage ==
    /\ staged < routed
    /\ staged' = staged + 1
    /\ UNCHANGED <<routed, gate, down>>

Gate ==
    /\ gate < routed
    /\ ~OrderCopy \/ gate < staged
    /\ gate' = gate + 1
    /\ UNCHANGED <<routed, staged, down>>

Down ==
    /\ down < gate
    /\ down' = down + 1
    /\ UNCHANGED <<routed, staged, gate>>

Next == Bucket \/ Stage \/ Gate \/ Down \/ (down = Layers /\ UNCHANGED vars)
Spec == Init /\ [][Next]_vars

CopiedBeforeUse == down <= gate /\ gate <= staged /\ staged <= routed
NoUnreadOverwrite == routed - down <= 1

====
