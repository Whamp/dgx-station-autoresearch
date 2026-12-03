---- MODULE GgufPrefillHandoff ----
EXTENDS Naturals, Sequences

CONSTANTS Stages, Chunks, WaitForReceive, WaitBeforeCopy, WaitForCapture, WaitForEngram
ASSUME Stages >= 2 /\ Chunks >= 2

VARIABLES produced, received, captured, engramReady
vars == <<produced, received, captured, engramReady>>
Devices == 1..Stages
Receivers == 2..Stages
EngramStages == 1..2

Init ==
    /\ produced = [g \in Devices |-> 0]
    /\ received = [g \in Devices |-> 0]
    /\ captured = [g \in Devices |-> 0]
    /\ engramReady = [g \in EngramStages |-> 0]

\* The host publishes each chunk's two mapped rows before the engine reads them.
PublishEngram(g) ==
    /\ g \in EngramStages
    /\ engramReady[g] < Chunks
    /\ IF g = 1 THEN engramReady[1] = engramReady[2]
                  ELSE engramReady[2] < engramReady[1]
    /\ engramReady' = [engramReady EXCEPT ![g] = @ + 1]
    /\ UNCHANGED <<produced, received, captured>>

\* A destination receives the previous stage's next output only after its
\* own scratch is free. Both transfers are ordered on its compute stream.
Copy(g) ==
    /\ g \in Receivers
    /\ received[g] = produced[g]
    /\ received[g] < produced[g - 1]
    /\ IF g = Stages THEN TRUE ELSE
            ~WaitBeforeCopy \/ received[g + 1] = produced[g]
    /\ received' = [received EXCEPT ![g] = @ + 1]
    /\ UNCHANGED <<produced, captured, engramReady>>

\* The producer's next launch waits for its current output to be consumed.
Run(g) ==
    /\ g \in Devices
    /\ produced[g] < Chunks
    /\ ~WaitForCapture \/ captured[g] = produced[g]
    /\ g = 1 \/ produced[g] < received[g]
    /\ IF g \in EngramStages THEN ~WaitForEngram \/ produced[g] < engramReady[g]
                            ELSE TRUE
    /\ IF g = Stages THEN TRUE ELSE
            ~WaitForReceive \/ received[g + 1] = produced[g]
    /\ produced' = [produced EXCEPT ![g] = @ + 1]
    /\ UNCHANGED <<received, captured, engramReady>>

\* Capture is ordered after the current chunk's scatter and before reuse.
Capture(g) ==
    /\ g \in Devices
    /\ captured[g] < produced[g]
    /\ captured' = [captured EXCEPT ![g] = @ + 1]
    /\ UNCHANGED <<produced, received, engramReady>>

Next ==
    \/ \E g \in EngramStages: PublishEngram(g)
    \/ \E g \in Receivers: Copy(g)
    \/ \E g \in Devices: Run(g)
    \/ \E g \in Devices: Capture(g)
    \/ ((\A g \in Devices: captured[g] = Chunks) /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ produced \in [Devices -> 0..Chunks]
    /\ received \in [Devices -> 0..Chunks]
    /\ captured \in [Devices -> 0..Chunks]
    /\ engramReady \in [EngramStages -> 0..Chunks]

CausalInputs ==
    \A g \in Receivers:
        /\ produced[g] <= received[g]
        /\ received[g] <= produced[g - 1]

NoUnreadOverwrite ==
    \A g \in 1..(Stages - 1): produced[g] <= received[g + 1] + 1


NoIngressOverwrite ==
    \A g \in 2..(Stages - 1):
        received[g] > produced[g] => received[g + 1] = produced[g]

NoWindowOverwrite ==
    \A g \in Devices: produced[g] <= captured[g] + 1

NoUnreadyEngram ==
    \A g \in EngramStages: produced[g] <= engramReady[g]

====
