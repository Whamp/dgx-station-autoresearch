---- MODULE GgufColdSlabs ----
EXTENDS Naturals

CONSTANTS Layers, Waves, Banks, WaitForConsumption
ASSUME Layers % Banks = 0

VARIABLES uploaded, consumed, reading
vars == <<uploaded, consumed, reading>>
Total == Layers * Waves

Init ==
    /\ uploaded = 0
    /\ consumed = 0
    /\ reading = FALSE

\* A complete transfer publishes the slab. The copy stream waits for the
\* previous reader of its bank before DMA can overwrite that slab.
Upload ==
    /\ uploaded < Total
    /\ (~WaitForConsumption \/ uploaded < consumed + Banks)
    /\ uploaded' = uploaded + 1
    /\ UNCHANGED <<consumed, reading>>

Begin ==
    /\ ~reading
    /\ consumed < uploaded
    /\ reading' = TRUE
    /\ UNCHANGED <<uploaded, consumed>>

Finish ==
    /\ reading
    /\ consumed' = consumed + 1
    /\ reading' = FALSE
    /\ UNCHANGED uploaded

Next ==
    \/ Upload
    \/ Begin
    \/ Finish
    \/ (consumed = Total /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ uploaded \in 0..Total
    /\ consumed \in 0..Total
    /\ reading \in BOOLEAN

CausalReads == IF reading THEN consumed < uploaded ELSE consumed <= uploaded
NoBankOverwrite == uploaded <= consumed + Banks
====
