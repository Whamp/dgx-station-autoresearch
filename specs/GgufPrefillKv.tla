---- MODULE GgufPrefillKv ----
EXTENDS Naturals

CONSTANTS Views, WaitForProducer, WaitForAttention
ASSUME Views >= 2

VARIABLES published, copied, consumed
vars == <<published, copied, consumed>>

Init == /\ published = 0 /\ copied = 0 /\ consumed = 0

\* A view is either compressed BF16 KV or the BF16 indexer keys. The producer
\* finishes writing the mapped source before publishing it. A consumer on a
\* different GPU sees the same completion through the upstream stage handoff.
Publish ==
    /\ published < Views
    /\ published' = published + 1
    /\ UNCHANGED <<copied, consumed>>

\* H2D and every consumer (sparse attention or index scoring) use one stream.
\* The next view can replace a different source layer, chunk, or slot in the
\* same buffer. Each buffer independently follows this protocol.
Copy ==
    /\ copied < Views
    /\ ~WaitForProducer \/ copied < published
    /\ ~WaitForAttention \/ copied = consumed
    /\ copied' = copied + 1
    /\ UNCHANGED <<published, consumed>>

\* Consume a view when its last reader finishes. A second layer can read the
\* same source and chunk before this action when the buffer is still live.
Attend ==
    /\ consumed < copied
    /\ consumed' = consumed + 1
    /\ UNCHANGED <<published, copied>>

Next == Publish \/ Copy \/ Attend \/ (consumed = Views /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars

PublishedBeforeCopy == copied <= published
NoUnreadOverwrite == copied - consumed <= 1

====
