--------------------------- MODULE PrefixChunkCharge -------------------------
EXTENDS Naturals
CONSTANT CountOnce, KeepUntilLast
VARIABLES first, second, bytes
vars == <<first, second, bytes>>
Init == /\ first = FALSE /\ second = FALSE /\ bytes = 0
SetOwner(i, add) ==
    LET owned == IF i = 0 THEN first ELSE second
        other == IF i = 0 THEN second ELSE first
        backing == IF (IF add THEN CountOnce ELSE KeepUntilLast) /\ other THEN 0 ELSE 4
    IN /\ owned # add
       /\ first' = IF i = 0 THEN add ELSE first
       /\ second' = IF i = 1 THEN add ELSE second
       /\ bytes' = IF add THEN bytes + 2 + backing ELSE bytes - (2 + backing)
Next == \E i \in {0,1}, add \in BOOLEAN : SetOwner(i, add)
Spec == Init /\ [][Next]_vars
PhysicalCharge == bytes = (IF first THEN 2 ELSE 0) + (IF second THEN 2 ELSE 0)
                           + (IF first \/ second THEN 4 ELSE 0)
=============================================================================
