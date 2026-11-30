//! Explicit lifecycle machine for one paged MLA KV block.
//!
//! Before this module the block phase was implicit in three places at once:
//! `BlockEntry::ref_count`, `BlockEntry::prefix_hash`, and membership in
//! `PagedKvAllocator::free_list` / `prefix_index`. Two independent fields plus two
//! containers encode three mutually exclusive phases, so unreachable-but-
//! representable combinations existed (`refs == 0` + `hash == Some` while still
//! referenced, `refs >= 1` while on the free list) and every transition had to
//! re-derive the phase at each call site.
//!
//! This machine makes the phase one enum, the inputs events, and the bookkeeping
//! (prefix-index insert/remove, free-list push/pull) effects. `step` is pure;
//! `perform` mutates the allocator's containers. Behavior is unchanged from the
//! previous `ref_count`/`prefix_hash` logic — see the tests at the bottom of
//! `kv_cache.rs` for the preserved invariants.
//!
//! Effects are a fixed-size struct rather than `Vec<Effect>` on purpose: this
//! machine runs per KV block on the decode hot path (a 1M-token request touches
//! up to 65,536 blocks), and a heap-allocated effect list would be per-token heap
//! churn. Every transition emits at most one unindex + one index + one free-list
//! change, so the struct is the complete effect language.

use std::collections::HashMap;

use crate::kv_cache::PrefixHash;

const NONE: u32 = u32::MAX;

/// O(1) intrusive doubly-linked LRU free list over dense block IDs `0..capacity`.
///
/// Replaces `VecDeque::iter().position() + remove()` which was `O(num_blocks)` per matched
/// prefix block (`~936 ms` on a 45k-token warm cache hit at 1M-block capacity!).
#[derive(Debug)]
pub struct IntrusiveFreeList {
    prev: Vec<u32>,
    next: Vec<u32>,
    present: Vec<bool>,
    head: u32,
    tail: u32,
    len: usize,
}

impl IntrusiveFreeList {
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            prev: vec![NONE; capacity],
            next: vec![NONE; capacity],
            present: vec![false; capacity],
            head: NONE,
            tail: NONE,
            len: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn ensure_capacity(&mut self, id: usize) {
        if id >= self.present.len() {
            let new_len = (id + 1).max(self.present.len() * 2);
            self.prev.resize(new_len, NONE);
            self.next.resize(new_len, NONE);
            self.present.resize(new_len, false);
        }
    }

    #[inline]
    pub fn push_back(&mut self, id: usize) {
        self.ensure_capacity(id);
        if self.present[id] {
            return;
        }
        let id_u = id as u32;
        self.prev[id] = self.tail;
        self.next[id] = NONE;
        if self.tail != NONE {
            self.next[self.tail as usize] = id_u;
        } else {
            self.head = id_u;
        }
        self.tail = id_u;
        self.present[id] = true;
        self.len += 1;
    }

    #[inline]
    pub fn pop_front(&mut self) -> Option<usize> {
        if self.head == NONE {
            return None;
        }
        let id = self.head as usize;
        let next = self.next[id];
        self.head = next;
        if next != NONE {
            self.prev[next as usize] = NONE;
        } else {
            self.tail = NONE;
        }
        self.prev[id] = NONE;
        self.next[id] = NONE;
        self.present[id] = false;
        self.len -= 1;
        Some(id)
    }

    #[inline]
    pub fn remove_id(&mut self, id: usize) {
        if id >= self.present.len() || !self.present[id] {
            return;
        }
        let p = self.prev[id];
        let n = self.next[id];
        if p != NONE {
            self.next[p as usize] = n;
        } else {
            self.head = n;
        }
        if n != NONE {
            self.prev[n as usize] = p;
        } else {
            self.tail = p;
        }
        self.prev[id] = NONE;
        self.next[id] = NONE;
        self.present[id] = false;
        self.len -= 1;
    }

    #[cfg(test)]
    pub fn iter(&self) -> IntrusiveFreeListIter<'_> {
        IntrusiveFreeListIter {
            list: self,
            cur: self.head,
        }
    }
}

#[cfg(test)]
pub struct IntrusiveFreeListIter<'a> {
    list: &'a IntrusiveFreeList,
    cur: u32,
}

#[cfg(test)]
impl Iterator for IntrusiveFreeListIter<'_> {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        if self.cur == NONE {
            return None;
        }
        let id = self.cur as usize;
        self.cur = self.list.next[id];
        Some(id)
    }
}

/// Everything one block must remember to decide what happens next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct State {
    pub phase: Phase,
}

/// Mutually exclusive block phases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Never used, or evicted: on the free list and not reachable through the prefix index.
    Free,
    /// Unreferenced but reachable through the prefix index; on the free list in LRU order.
    Cached(PrefixHash),
    /// Referenced by `refs >= 1` sequences; `hash` is `Some` when it carries a cached prefix.
    InUse { hash: Option<PrefixHash>, refs: u32 },
}

impl State {
    #[inline]
    pub fn free() -> Self {
        Self {
            phase: Phase::Free,
        }
    }
}

/// Inputs to the block machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    /// A prompt matched this block's prefix hash (the allocator found it in the index).
    Match,
    /// The allocator handed this block out for a new sequence, caching `hash` for it.
    Allocate(Option<PrefixHash>),
    /// One sequence released its reference to this block.
    Release,
}

/// Free-list membership change requested by a transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreeList {
    Unchanged,
    /// Append to the LRU tail (block became unreferenced).
    Push,
    /// Remove from wherever it sits (a cached block was resurrected by a match).
    Pull,
}

/// Work a transition requests, as data. `perform` executes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Effect {
    /// Prefix-index entry to remove, if it still maps to this block.
    pub unindex: Option<PrefixHash>,
    /// Prefix-index entry to insert for this block.
    pub index: Option<PrefixHash>,
    pub free_list: FreeList,
}

impl Effect {
    #[inline]
    pub fn none() -> Self {
        Self {
            unindex: None,
            index: None,
            free_list: FreeList::Unchanged,
        }
    }
}

/// The one atomic block transition: pure, deterministic, no I/O, no clock.
///
/// Ordering/failure notes: a block is only ever `Allocate`d after it was popped
/// from the free list, so `Phase::InUse` on `Allocate` and `Release` on an
/// unreferenced phase are unreachable states. They are kept as explicit,
/// debug-asserted branches instead of a catch-all so a broken invariant is loud
/// in debug builds while release-mode behavior stays the previous unconditional
/// refcount arithmetic.
pub fn step(state: State, event: Event) -> (State, Effect) {
    match state.phase {
        Phase::Free => match event {
            Event::Match => {
                // Unreachable through the prefix index (which never holds `Free` blocks).
                debug_assert!(false);
                (
                    State {
                        phase: Phase::InUse {
                            hash: None,
                            refs: 1,
                        },
                    },
                    Effect::none(),
                )
            }
            Event::Allocate(hash) => (
                State {
                    phase: Phase::InUse { hash, refs: 1 },
                },
                Effect {
                    unindex: None,
                    index: hash,
                    free_list: FreeList::Unchanged,
                },
            ),
            Event::Release => {
                debug_assert!(false);
                (state, Effect::none())
            }
        },
        Phase::Cached(old) => match event {
            Event::Match => (
                State {
                    phase: Phase::InUse {
                        hash: Some(old),
                        refs: 1,
                    },
                },
                Effect {
                    unindex: None,
                    index: None,
                    free_list: FreeList::Pull,
                },
            ),
            Event::Allocate(hash) => (
                State {
                    phase: Phase::InUse { hash, refs: 1 },
                },
                Effect {
                    unindex: Some(old),
                    index: hash,
                    free_list: FreeList::Unchanged,
                },
            ),
            Event::Release => {
                debug_assert!(false);
                (state, Effect::none())
            }
        },
        Phase::InUse { hash, refs } => match event {
            Event::Match => (
                State {
                    phase: Phase::InUse {
                        hash,
                        refs: refs.saturating_add(1),
                    },
                },
                Effect::none(),
            ),
            Event::Allocate(next_hash) => {
                // Unreachable: the allocator only hands out free-list blocks, which are
                // never referenced. Preserved as the previous unconditional `refs = 1`.
                debug_assert!(false);
                (
                    State {
                        phase: Phase::InUse {
                            hash: next_hash,
                            refs: 1,
                        },
                    },
                    Effect {
                        unindex: hash,
                        index: next_hash,
                        free_list: FreeList::Unchanged,
                    },
                )
            }
            Event::Release => {
                if refs > 1 {
                    (
                        State {
                            phase: Phase::InUse {
                                hash,
                                refs: refs - 1,
                            },
                        },
                        Effect::none(),
                    )
                } else {
                    // Last reference: keep the prefix hash cached on the LRU free list so a
                    // later agentic turn can reuse it, exactly as before.
                    let phase = match hash {
                        Some(h) => Phase::Cached(h),
                        None => Phase::Free,
                    };
                    (
                        State { phase },
                        Effect {
                            unindex: None,
                            index: None,
                            free_list: FreeList::Push,
                        },
                    )
                }
            }
        },
    }
}

/// Executes the bookkeeping a transition requested. No policy lives here.
pub fn perform(
    effect: Effect,
    block_id: usize,
    prefix_index: &mut HashMap<PrefixHash, usize>,
    free_list: &mut IntrusiveFreeList,
) {
    if let Some(old) = effect.unindex {
        if prefix_index.get(&old) == Some(&block_id) {
            prefix_index.remove(&old);
        }
    }
    if let Some(h) = effect.index {
        prefix_index.insert(h, block_id);
    }
    match effect.free_list {
        FreeList::Unchanged => {}
        FreeList::Push => free_list.push_back(block_id),
        FreeList::Pull => free_list.remove_id(block_id),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hash(n: u64) -> PrefixHash {
        PrefixHash(n)
    }

    #[test]
    fn fresh_block_allocation_indexes_the_hands_out_hash() {
        let (next, eff) = step(State::free(), Event::Allocate(Some(hash(7))));
        assert_eq!(
            next.phase,
            Phase::InUse {
                hash: Some(hash(7)),
                refs: 1
            }
        );
        assert_eq!(eff.unindex, None);
        assert_eq!(eff.index, Some(hash(7)));
        assert_eq!(eff.free_list, FreeList::Unchanged);
    }

    #[test]
    fn allocting_a_cached_block_evicts_its_old_index_entry() {
        let cached = State {
            phase: Phase::Cached(hash(3)),
        };
        let (next, eff) = step(cached, Event::Allocate(None));
        assert_eq!(
            next.phase,
            Phase::InUse {
                hash: None,
                refs: 1
            }
        );
        assert_eq!(eff.unindex, Some(hash(3)));
        assert_eq!(eff.index, None);
    }

    #[test]
    fn matching_a_cached_block_resurrests_it_off_the_free_list() {
        let cached = State {
            phase: Phase::Cached(hash(11)),
        };
        let (next, eff) = step(cached, Event::Match);
        assert_eq!(
            next.phase,
            Phase::InUse {
                hash: Some(hash(11)),
                refs: 1
            }
        );
        assert_eq!(eff.free_list, FreeList::Pull);
        assert_eq!(eff.index, None, "an existing index entry is left in place");
    }

    #[test]
    fn duplicate_matches_only_add_references() {
        let mut state = State::free();
        state = step(state, Event::Allocate(Some(hash(5)))).0;
        state = step(state, Event::Match).0;
        state = step(state, Event::Match).0;
        assert_eq!(
            state.phase,
            Phase::InUse {
                hash: Some(hash(5)),
                refs: 3
            }
        );
    }

    #[test]
    fn releases_keep_the_block_cached_until_the_last_reference() {
        let mut state = step(State::free(), Event::Allocate(Some(hash(9)))).0;
        state = step(state, Event::Match).0; // refs 2
        let (state, eff) = step(state, Event::Release);
        assert_eq!(
            state.phase,
            Phase::InUse {
                hash: Some(hash(9)),
                refs: 1
            }
        );
        assert_eq!(eff.free_list, FreeList::Unchanged, "still referenced: not on the free list");

        let (state, eff) = step(state, Event::Release);
        assert_eq!(state.phase, Phase::Cached(hash(9)));
        assert_eq!(eff.free_list, FreeList::Push);
        assert_eq!(eff.unindex, None, "the cached hash stays reachable");
    }

    #[test]
    fn unreferenced_hashless_block_returns_to_free_not_cached() {
        let state = step(State::free(), Event::Allocate(None)).0;
        let (state, eff) = step(state, Event::Release);
        assert_eq!(state.phase, Phase::Free);
        assert_eq!(eff.free_list, FreeList::Push);
    }

    #[test]
    fn perform_unindexes_only_when_the_entry_still_points_at_this_block() {
        let mut index: HashMap<PrefixHash, usize> = HashMap::new();
        let mut free_list = IntrusiveFreeList::with_capacity(16);
        index.insert(hash(1), 4);

        // A stale effect for a block that no longer owns the entry must not remove it.
        perform(
            Effect {
                unindex: Some(hash(1)),
                index: None,
                free_list: FreeList::Unchanged,
            },
            9,
            &mut index,
            &mut free_list,
        );
        assert_eq!(index.get(&hash(1)), Some(&4));

        perform(
            Effect {
                unindex: Some(hash(1)),
                index: Some(hash(2)),
                free_list: FreeList::Push,
            },
            4,
            &mut index,
            &mut free_list,
        );
        assert_eq!(index.get(&hash(1)), None);
        assert_eq!(index.get(&hash(2)), Some(&4));
        assert_eq!(free_list.len(), 1);
    }

    #[test]
    fn perform_pull_removes_the_block_from_its_lru_position() {
        let mut index: HashMap<PrefixHash, usize> = HashMap::new();
        let mut free_list = IntrusiveFreeList::with_capacity(16);
        free_list.push_back(0);
        free_list.push_back(5);
        free_list.push_back(9);
        perform(
            Effect {
                unindex: None,
                index: None,
                free_list: FreeList::Pull,
            },
            5,
            &mut index,
            &mut free_list,
        );
        assert_eq!(free_list.len(), 2);
        assert_eq!(free_list.iter().collect::<Vec<usize>>(), vec![0, 9]);
    }

    #[test]
    fn intrusive_free_list_scales_o1_at_1m_blocks() {
        let mut kv = crate::kv_cache::PagedKvAllocator::new(1_048_576);
        let prompt: Vec<u32> = (0..45_349u32).collect();
        let mut blocks = Vec::new();
        let mut parent = 0u64;
        for b in 0..(prompt.len() / 16) {
            let h = PrefixHash::chain(parent, &prompt[b * 16..(b + 1) * 16]);
            parent = h.0;
            blocks.push(kv.alloc_block(Some(h)).unwrap());
        }
        kv.release_blocks(&blocks);

        let t0 = std::time::Instant::now();
        let (matched, cached) = kv.match_prefix(&prompt);
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(matched.len(), blocks.len());
        assert_eq!(cached, blocks.len() * 16);
        assert!(
            dt_ms < 50.0,
            "match_prefix on 45k tokens / 1M blocks took {dt_ms:.2} ms (expected < 5 ms O(1))"
        );
    }
}
