---- MODULE GgufPrefillKv ----
EXTENDS Naturals

CONSTANTS Views, WaitForProducer, WaitForAttention
ASSUME Views >= 2

VARIABLES published, copied, consumed
vars == <<published, copied, consumed>>

Init == /\ published = 0 /\ copied = 0 /\ consumed = 0

\* The compressor finishes the mapped writes. A consumer on a different GPU
\* sees the same completion through the upstream stage handoff.
Publish ==
    /\ published < Views
    /\ published' = published + 1
    /\ UNCHANGED <<copied, consumed>>

\* H2D and attention are on one stream. The next view may represent a
\* different source layer, chunk, or slot and overwrites the same buffer.
Copy ==
    /\ copied < Views
    /\ ~WaitForProducer \/ copied < published
    /\ ~WaitForAttention \/ copied = consumed
    /\ copied' = copied + 1
    /\ UNCHANGED <<published, consumed>>

Attend ==
    /\ consumed < copied
    /\ consumed' = consumed + 1
    /\ UNCHANGED <<published, copied>>

Next == Publish \/ Copy \/ Attend \/ (consumed = Views /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars

PublishedBeforeCopy == copied <= published
NoUnreadOverwrite == copied - consumed <= 1

====
