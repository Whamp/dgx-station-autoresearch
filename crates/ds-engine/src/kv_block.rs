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

use std::collections::{HashMap, VecDeque};

use crate::kv_cache::PrefixHash;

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
    free_list: &mut VecDeque<usize>,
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
        FreeList::Pull => {
            if let Some(pos) = free_list.iter().position(|&id| id == block_id) {
                free_list.remove(pos);
            }
        }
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
        let mut state = step(State::free(), Event::Allocate(None)).0;
        let (state, eff) = step(state, Event::Release);
        assert_eq!(state.phase, Phase::Free);
        assert_eq!(eff.free_list, FreeList::Push);
    }

    #[test]
    fn perform_unindexes_only_when_the_entry_still_points_at_this_block() {
        let mut index: HashMap<PrefixHash, usize> = HashMap::new();
        let mut free_list: VecDeque<usize> = VecDeque::new();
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
        let mut free_list: VecDeque<usize> = VecDeque::new();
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
        assert_eq!(free_list.iter().copied().collect::<Vec<usize>>(), vec![0, 9]);
    }
}
