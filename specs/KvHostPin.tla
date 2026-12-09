---------------------------- MODULE KvHostPin ----------------------------
\* Host RAM pinning of each slot's compressed KV on the four-GPU pipeline
\* (`crates/ds-engine/src/model/kv_host.rs`, `scheduler.rs: admit_waiting_sequences_with_limit`).
\*
\* Admission reserves a slot's rows (`reserve_slot_kv`). It first releases the slot's rows beyond the
\* new request. When RAM is still short, it releases the rows of every slot without a running
\* request and moves or drops the prefix snapshots held in RAM. If the rows still do not fit, the
\* request waits. A finished request's post-decode snapshot is copied out of its slot in the same
\* scheduler pass that frees the slot, before the next admission.
\*
\* Units are pinned chunks. Verifies:
\*   1. `RamBound`: pinned KV plus RAM snapshots never exceed the RAM budget.
\*   2. `GpuReadsPinnedRows`: a running request's GPU passes touch only pinned rows.
\*   3. `SnapshotsReadPinnedRows`: a snapshot copy reads rows that are still pinned.

EXTENDS Naturals, FiniteSets

CONSTANTS
  NumSlots,          \* KV slots (e.g. 2)
  MaxNeed,           \* Largest request, in chunks
  RamUnits,          \* Chunks of RAM above the reserve
  BrokenEarlyAdmit,  \* TRUE admits while a finished slot's snapshot is still uncopied
  BrokenNoPin        \* TRUE admits without pinning the reserved rows

Slots == 1..NumSlots

VARIABLES
  phase,          \* [Slots -> {"idle", "running", "finished"}]; "finished" = freed, snapshot not copied
  need,           \* [Slots -> 0..MaxNeed]: rows the slot's current or last request uses
  pinned,         \* [Slots -> 0..MaxNeed]: rows pinned from the slot's start
  snap,           \* Chunks of RAM held by prefix snapshots
  gpuViolation,   \* A GPU pass touched an unpinned row
  snapViolation   \* A snapshot copy read a released row

vars == <<phase, need, pinned, snap, gpuViolation, snapViolation>>

RECURSIVE SumFn(_, _)
SumFn(f, S) ==
  IF S = {} THEN 0
  ELSE LET x == CHOOSE y \in S : TRUE IN f[x] + SumFn(f, S \ {x})

Used(p, s) == SumFn(p, Slots) + s

TypeOK ==
  /\ phase \in [Slots -> {"idle", "running", "finished"}]
  /\ need \in [Slots -> 0..MaxNeed]
  /\ pinned \in [Slots -> 0..MaxNeed]
  /\ snap \in 0..RamUnits
  /\ gpuViolation \in BOOLEAN
  /\ snapViolation \in BOOLEAN

Init ==
  /\ phase = [x \in Slots |-> "idle"]
  /\ need = [x \in Slots |-> 0]
  /\ pinned = [x \in Slots |-> 0]
  /\ snap = 0
  /\ gpuViolation = FALSE
  /\ snapViolation = FALSE

\* Admit a request that uses `n` chunks into idle slot `s`, or make room and let it wait.
Admit(s, n) ==
  /\ phase[s] = "idle"
  /\ BrokenEarlyAdmit \/ \A x \in Slots : phase[x] # "finished"
  /\ LET own == [pinned EXCEPT ![s] = IF @ > n THEN n ELSE @]
         short == n - own[s] > RamUnits - Used(own, snap)
         kept == [x \in Slots |-> IF short /\ x # s /\ phase[x] # "running" THEN 0 ELSE own[x]]
         snapAfter == IF short THEN 0 ELSE snap
         fits == n - kept[s] <= RamUnits - Used(kept, snapAfter)
     IN /\ snap' = snapAfter
        /\ IF fits
             THEN /\ pinned' = [kept EXCEPT ![s] = IF BrokenNoPin THEN @ ELSE n]
                  /\ phase' = [phase EXCEPT ![s] = "running"]
                  /\ need' = [need EXCEPT ![s] = n]
             ELSE /\ pinned' = kept
                  /\ UNCHANGED <<phase, need>>
  /\ UNCHANGED <<gpuViolation, snapViolation>>

\* A prefill, decode or verify pass of slot `s`.
GpuPass(s) ==
  /\ phase[s] = "running"
  /\ gpuViolation' = (gpuViolation \/ pinned[s] < need[s])
  /\ UNCHANGED <<phase, need, pinned, snap, snapViolation>>

\* The request ends and its slot returns to the free list.
Finish(s) ==
  /\ phase[s] = "running"
  /\ phase' = [phase EXCEPT ![s] = "finished"]
  /\ UNCHANGED <<need, pinned, snap, gpuViolation, snapViolation>>

\* A cancelled request frees its slot without a snapshot.
Cancel(s) ==
  /\ phase[s] = "running"
  /\ phase' = [phase EXCEPT ![s] = "idle"]
  /\ UNCHANGED <<need, pinned, snap, gpuViolation, snapViolation>>

\* Copy the finished request's rows into a snapshot: RAM when it has room, otherwise NVMe.
SaveSnapshot(s) ==
  /\ phase[s] = "finished"
  /\ snapViolation' = (snapViolation \/ pinned[s] < need[s])
  /\ snap' = IF Used(pinned, snap) < RamUnits THEN snap + 1 ELSE snap
  /\ phase' = [phase EXCEPT ![s] = "idle"]
  /\ UNCHANGED <<need, pinned, gpuViolation>>

Next ==
  \E s \in Slots :
    \/ \E n \in 1..MaxNeed : Admit(s, n)
    \/ GpuPass(s)
    \/ Finish(s)
    \/ Cancel(s)
    \/ SaveSnapshot(s)

Spec == Init /\ [][Next]_vars

RamBound == Used(pinned, snap) <= RamUnits
GpuReadsPinnedRows == ~gpuViolation
SnapshotsReadPinnedRows == ~snapViolation
=============================================================================
