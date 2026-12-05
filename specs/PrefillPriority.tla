---------------------------- MODULE PrefillPriority ----------------------------
CONSTANT Rotate
VARIABLES shortNext, chosenShort, missedShort, missedLong, starved
vars == <<shortNext, chosenShort, missedShort, missedLong, starved>>
Init == /\ shortNext = TRUE /\ chosenShort = FALSE
        /\ missedShort = FALSE /\ missedLong = FALSE /\ starved = FALSE

Select(hasShort, hasLong) ==
    LET short == hasShort /\ (~hasLong \/ shortNext)
        skipShort == hasShort /\ ~short
        skipLong == hasLong /\ short
    IN /\ (hasShort \/ hasLong)
       /\ chosenShort' = short
       /\ shortNext' = IF Rotate THEN ~short ELSE shortNext
       /\ missedShort' = skipShort /\ missedLong' = skipLong
       /\ starved' = ((missedShort /\ skipShort) \/ (missedLong /\ skipLong))

Next == \E hasShort \in BOOLEAN, hasLong \in BOOLEAN : Select(hasShort, hasLong)
Spec == Init /\ [][Next]_vars
BothClassesProgress == ~starved
===============================================================================
