---- MODULE GgufLiveExperts ----
EXTENDS Naturals
CONSTANT WaitForCopy
VARIABLES active, spare, writing, ready, readSlot
vars == <<active, spare, writing, ready, readSlot>>
Init == /\ active = 0 /\ spare = 1 /\ writing = 2 /\ ready = FALSE /\ readSlot = 2

\* One layer and one replacement. Cold experts always retain immutable host backing.
BeginRead == /\ readSlot = 2 /\ readSlot' = active /\ UNCHANGED <<active, spare, writing, ready>>
Join == /\ readSlot # 2 /\ readSlot' = 2 /\ UNCHANGED <<active, spare, writing, ready>>
Upload == /\ writing = 2 /\ ~ready /\ writing' = spare /\ UNCHANGED <<active, spare, ready, readSlot>>
Finish == /\ writing # 2 /\ writing' = 2 /\ ready' = TRUE /\ UNCHANGED <<active, spare, readSlot>>
Publish == /\ readSlot = 2 /\ (ready \/ (~WaitForCopy /\ writing # 2))
           /\ active' = spare /\ spare' = active /\ ready' = FALSE
           /\ UNCHANGED <<readSlot, writing>>
Next == BeginRead \/ Join \/ Upload \/ Finish \/ Publish
Spec == Init /\ [][Next]_vars
TypeOK == /\ active \in 0..1 /\ spare = 1 - active /\ writing \in 0..2 /\ readSlot \in 0..2 /\ ready \in BOOLEAN
PublishedBytesReady == writing # active
ReadSlotStable == readSlot = 2 \/ readSlot = active
====
