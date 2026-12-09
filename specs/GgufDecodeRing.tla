---- MODULE GgufDecodeRing ----
\* Per-layer decode expert-reuse ring on one RTX 3090 (crates/ds-cuda/csrc/ds_gguf_gemm.cu:
\* DsGgufDecodeRingMeta, stage_iq3_decode_plan, stage_iq3_decode_copy and their launch).
\*
\* Each decode step of a layer routes a set of cold (host-resident) experts. On the stage
\* stream the plan kernel keeps a hit in its ring slot, gives each miss a ring slot that this
\* step does not use (least recently stamped in the kernel; any unused slot here), then a
\* transient shared-buffer slot, and otherwise reads the expert from host memory directly.
\* The copy kernel then writes the missed experts' bytes. The main stream records start_ev
\* before the step, waits on done_ev before the cold-expert compute, and the next step's
\* start_ev follows that compute in stream order.
\*
\* Expert bytes are immutable per expert id: promotion only changes pointer tables, so a slot
\* that holds expert e stays valid for e. Hence data[s] = e models "slot s holds e's bytes".
\* The LRU order is a performance policy, so any unused victim is allowed; safety holds for all.
EXTENDS Naturals, FiniteSets

CONSTANTS NExperts, NSlots, NBuf, Steps, MaxReq, WaitStart, WaitDone, RespectUsed

Experts == 1..NExperts
Ring == 1..NSlots
BufSlots == (NSlots + 1)..(NSlots + NBuf)
Staged == Ring \cup BufSlots
Host == 0                    \* unbuffered: compute reads the expert from host memory
Pending == NSlots + NBuf + 1 \* the plan for this step has not been written yet
None == 0                    \* empty slot
ReqSets == {r \in SUBSET Experts : r # {} /\ Cardinality(r) <= MaxReq}

VARIABLES reqs, owner, data, plans, copies, mstep, mpc, sstep, spc, startRec, doneRec
vars == <<reqs, owner, data, plans, copies, mstep, mpc, sstep, spc, startRec, doneRec>>

Init ==
    /\ reqs \in [1..Steps -> ReqSets]
    /\ owner = [s \in Ring |-> None]
    /\ data = [s \in Staged |-> None]
    /\ plans = [k \in 1..Steps |-> [e \in reqs[k] |-> Pending]]
    /\ copies = {}
    /\ mstep = 1 /\ mpc = "start"
    /\ sstep = 1 /\ spc = "wait"
    /\ startRec = 0 /\ doneRec = 0

\* ---- Main stream: record start_ev, hot experts, wait done_ev, read cold experts. ----
RecordStart ==
    /\ mpc = "start"
    /\ startRec' = mstep
    /\ mpc' = "wait"
    /\ UNCHANGED <<reqs, owner, data, plans, copies, mstep, sstep, spc, doneRec>>

BeginCold ==
    /\ mpc = "wait"
    /\ ~WaitDone \/ doneRec >= mstep
    /\ mpc' = "read"
    /\ UNCHANGED <<reqs, owner, data, plans, copies, mstep, sstep, spc, startRec, doneRec>>

EndCold ==
    /\ mpc = "read"
    /\ mstep' = mstep + 1
    /\ mpc' = IF mstep = Steps THEN "end" ELSE "start"
    /\ UNCHANGED <<reqs, owner, data, plans, copies, sstep, spc, startRec, doneRec>>

\* ---- Stage stream: wait start_ev, plan, copy, record done_ev. ----
StageWait ==
    /\ spc = "wait"
    /\ sstep <= Steps
    /\ ~WaitStart \/ startRec >= sstep
    /\ spc' = "plan"
    /\ UNCHANGED <<reqs, owner, data, plans, copies, mstep, mpc, sstep, startRec, doneRec>>

Hit(e) == \E s \in Ring : owner[s] = e
Taken(r, a, x) == \E f \in r : a[f] = x

ValidPlan(r, a) ==
    /\ \A e \in r : Hit(e) => (a[e] \in Ring /\ owner[a[e]] = e)
    /\ \A e \in r : ~Hit(e) => (a[e] \in Ring => owner[a[e]] # e)
    \* A miss takes only a slot that no other routed expert of this step uses.
    /\ \A e \in r : (~Hit(e) /\ a[e] \in Ring /\ RespectUsed) =>
            \A f \in r \ {e} : a[f] # a[e]
    /\ \A e, f \in r : (e # f /\ a[e] \in BufSlots) => a[e] # a[f]
    /\ \A e \in r : a[e] \in BufSlots => \A s \in Ring : Taken(r, a, s)
    /\ \A e \in r : a[e] = Host => \A b \in BufSlots : Taken(r, a, b)

Plan ==
    /\ spc = "plan"
    /\ LET r == reqs[sstep] IN
       \E a \in [r -> {Host} \cup Staged] :
          LET miss == {e \in r : a[e] \in Staged /\ ~(a[e] \in Ring /\ owner[a[e]] = e)} IN
          /\ ValidPlan(r, a)
          /\ plans' = [plans EXCEPT ![sstep] = a]
          /\ copies' = {<<e, a[e]>> : e \in miss}
          /\ owner' = [s \in Ring |->
                 IF \E e \in miss : a[e] = s THEN CHOOSE e \in miss : a[e] = s ELSE owner[s]]
    /\ spc' = "copy"
    /\ UNCHANGED <<reqs, data, mstep, mpc, sstep, startRec, doneRec>>

Copy ==
    /\ spc = "copy"
    /\ data' = [x \in Staged |->
           IF \E c \in copies : c[2] = x THEN (CHOOSE c \in copies : c[2] = x)[1] ELSE data[x]]
    /\ doneRec' = sstep
    /\ sstep' = sstep + 1
    /\ spc' = "wait"
    /\ copies' = {}
    /\ UNCHANGED <<reqs, owner, plans, mstep, mpc, startRec>>

Done == mpc = "end" /\ sstep > Steps /\ UNCHANGED vars

Next == RecordStart \/ BeginCold \/ EndCold \/ StageWait \/ Plan \/ Copy \/ Done
Spec == Init /\ [][Next]_vars

\* While the cold-expert compute runs, every staged expert it reads holds that expert's bytes.
ColdReadsOwnBytes ==
    mpc = "read" =>
        \A e \in reqs[mstep] :
            /\ plans[mstep][e] # Pending
            /\ plans[mstep][e] \in Staged => data[plans[mstep][e]] = e

\* Between steps the ring metadata matches the slot bytes, so a later hit is never stale.
OwnerMatchesBytes ==
    spc = "wait" => \A s \in Ring : owner[s] # None => data[s] = owner[s]

====
