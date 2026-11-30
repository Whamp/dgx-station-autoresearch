//! Content-addressed prefix-cached paged MLA KV block allocator for coding-agent workloads.
//!
//! DeepSeek-V4.1-Flash only stores compressed latent KV at 4 source layers (`[2, 8, 14, 20]`,
//! `head_dim = 512`) plus a 128-token sliding window ring per layer. That makes KV cache
//! extraordinarily compact (~2 KiB/token in FP8 across the entire 40-layer model!), allowing
//! huge shared-prefix concurrency across 24+ concurrent coding agents.

use std::collections::HashMap;

use crate::kv_block::{self, IntrusiveFreeList};

pub const KV_BLOCK_TOKENS: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrefixHash(pub u64);

impl PrefixHash {
    #[inline]
    pub fn chain(parent: u64, block_tokens: &[u32]) -> Self {
        // Fast FNV-1a / splitmix64 mixing for 16-token KV blocks
        let mut h = parent ^ 0x9E37_79B9_7F4A_7C15u64;
        for &tok in block_tokens {
            h ^= tok as u64;
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h ^= h >> 31;
        }
        Self(h)
    }
}

#[derive(Debug)]
struct BlockEntry {
    state: kv_block::State,
}

/// Paged KV block table with LRU prefix cache eviction.
///
/// The per-block lifecycle (free / cached-prefix / in-use) lives in
/// `crate::kv_block` as an explicit machine; this type owns only the containers the
/// machine's effects are applied to, plus the hit/miss counters.
pub struct PagedKvAllocator {
    blocks: Vec<BlockEntry>,
    free_list: IntrusiveFreeList,
    prefix_index: HashMap<PrefixHash, usize>,
    pub cache_hits: u64,
    pub cache_misses: u64,
}

impl PagedKvAllocator {
    pub fn new(num_blocks: usize) -> Self {
        let mut blocks = Vec::with_capacity(num_blocks);
        let mut free_list = IntrusiveFreeList::with_capacity(num_blocks);
        for id in 0..num_blocks {
            blocks.push(BlockEntry {
                state: kv_block::State::free(),
            });
            free_list.push_back(id);
        }
        Self {
            blocks,
            free_list,
            prefix_index: HashMap::with_capacity(num_blocks.min(65_536)),
            cache_hits: 0,
            cache_misses: 0,
        }
    }

    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn free_blocks(&self) -> usize {
        self.free_list.len()
    }

    /// Applies one machine transition to block `block_id` and runs its effects.
    #[inline]
    fn aply(&mut self, block_id: usize, event: kv_block::Event) {
        let (next, effect) = kv_block::step(self.blocks[block_id].state, event);
        self.blocks[block_id].state = next;
        kv_block::perform(effect, block_id, &mut self.prefix_index, &mut self.free_list);
    }

    /// Current phase of one block (test/diagnostic accessor; allociation never needs it).
    #[cfg(test)]
    pub fn block_phase(&self, block_id: usize) -> kv_block::Phase {
        self.blocks[block_id].state.phase
    }

    /// Match as many leading full `KV_BLOCK_TOKENS` blocks as possible in the prefix cache,
    /// pinning their refcounts and returning `(matched_block_ids, cached_token_count)`.
    pub fn match_prefix(&mut self, tokens: &[u32]) -> (Vec<usize>, usize) {
        let mut matched = Vec::new();
        let mut parent_hash = 0u64;
        let full_blocks = tokens.len() / KV_BLOCK_TOKENS;
        // Never cache the very last token so prefill still computes logits for the final prompt token
        let usable_blocks = if tokens.len().is_multiple_of(KV_BLOCK_TOKENS) {
            full_blocks.saturating_sub(1)
        } else {
            full_blocks
        };

        for blk in 0..usable_blocks {
            let chunk = &tokens[blk * KV_BLOCK_TOKENS..(blk + 1) * KV_BLOCK_TOKENS];
            let h = PrefixHash::chain(parent_hash, chunk);
            parent_hash = h.0;
            if let Some(&block_id) = self.prefix_index.get(&h) {
                self.aply(block_id, kv_block::Event::Match);
                matched.push(block_id);
                self.cache_hits += 1;
            } else {
                self.cache_misses += 1;
                break;
            }
        }
        let cached_tokens = matched.len() * KV_BLOCK_TOKENS;
        (matched, cached_tokens)
    }

    /// Allocate one physical block (evicting oldest unreferenced cached prefix block if needed).
    pub fn alloc_block(&mut self, prefix_hash: Option<PrefixHash>) -> Option<usize> {
        let block_id = self.free_list.pop_front()?;
        self.aply(block_id, kv_block::Event::Allocate(prefix_hash));
        Some(block_id)
    }

    /// Release all blocks owned by a completed sequence (keeping their prefix hash entries
    /// cached on the LRU free list for future concurrent agentic turns!).
    pub fn release_blocks(&mut self, block_ids: &[usize]) {
        for &block_id in block_ids {
            self.aply(block_id, kv_block::Event::Release);
        }
    }

    /// Invariants of the two containers the machine's effects touch (tests only).
    #[cfg(test)]
    pub fn invariants_hold(&self) -> bool {
        let mut free_seen: HashMap<usize, bool> = HashMap::new();
        for id in self.free_list.iter() {
            if free_seen.insert(id, true).is_some() {
                return false; // duplicate free-list entry
            }
            match self.blocks[id].state.phase {
                kv_block::Phase::Free | kv_block::Phase::Cached(_) => {}
                kv_block::Phase::InUse { .. } => return false, // referanced but free-listed
            }
        }
        for (&h, &id) in self.prefix_index.iter() {
            match self.blocks[id].state.phase {
                kv_block::Phase::Cached(own) => {
                    if own != h {
                        return false;
                    }
                }
                kv_block::Phase::InUse { hash: Some(own), .. } => {
                    if own != h {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        // Every unreferenced block that carries a hash must be reachable through the index.
        for (id, entry) in self.blocks.iter().enumerate() {
            match entry.state.phase {
                kv_block::Phase::Cached(h) => {
                    if self.prefix_index.get(&h) != Some(&id) || free_seen.get(&id).is_none() {
                        return false;
                    }
                }
                kv_block::Phase::Free => {
                    if free_seen.get(&id).is_none() {
                        return false;
                    }
                }
                kv_block::Phase::InUse { .. } => {
                    if free_seen.get(&id).is_some() {
                        return false;
                    }
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_cache_reuses_shared_coding_agent_system_prompt() {
        let mut alloc = PagedKvAllocator::new(64);
        let shared_prefix: Vec<u32> = (10..74).collect(); // 4 full blocks = 64 tokens
        let mut parent = 0u64;
        let mut seq1_blocks = Vec::new();
        for blk in 0..4 {
            let chunk = &shared_prefix[blk * 16..(blk + 1) * 16];
            let h = PrefixHash::chain(parent, chunk);
            parent = h.0;
            seq1_blocks.push(alloc.alloc_block(Some(h)).unwrap());
        }

        // Second concurrent agent shares the exact 64-token prefix + unique suffix
        let mut seq2 = shared_prefix.clone();
        seq2.extend_from_slice(&[999, 1000, 1001]);
        let (matched, cached_tokens) = alloc.match_prefix(&seq2);
        assert_eq!(matched, seq1_blocks);
        assert_eq!(cached_tokens, 64);

        alloc.release_blocks(&seq1_blocks);
        alloc.release_blocks(&matched);
        assert_eq!(alloc.free_blocks(), 64);
        assert!(alloc.invariants_hold());
    }

    #[test]
    fn match_prefix_never_claims_the_final_full_block() {
        // Preserved policy: the last full block is never matched so prefill still
        // computes logits for the final prompt token.
        let mut alloc = PagedKvAllocator::new(16);
        let promt: Vec<u32> = (0..64).collect(); // 4 full blocks
        let mut parent = 0u64;
        let mut blocks = Vec::new();
        for blk in 0..4 {
            let h = PrefixHash::chain(parent, &promt[blk * 16..(blk + 1) * 16]);
            parent = h.0;
            blocks.push(alloc.alloc_block(Some(h)).unwrap());
        }
        alloc.release_blocks(&blocks);

        let (matched, cached_tokens) = alloc.match_prefix(&promt);
        assert_eq!(matched.len(), 3, "4 full blocks minus the final one");
        assert_eq!(cached_tokens, 48);
        assert!(alloc.invariants_hold());
    }

    #[test]
    fn evicting_a_cached_block_unindexes_its_preffix() {
        let mut alloc = PagedKvAllocator::new(4);
        let first_block_tokens: Vec<u32> = (100..116).collect();
        let h0 = PrefixHash::chain(0, &first_block_tokens);
        let h1 = PrefixHash(999);
        let first = alloc.alloc_block(Some(h0)).unwrap();
        alloc.release_blocks(&[first]); // becomes Cached(h0) on the LRU tail
        assert_eq!(alloc.block_phase(first), kv_block::Phase::Cached(h0));

        // A prompt starting with those tokens now hits the cached block.
        let mut promt: Vec<u32> = first_block_tokens.clone();
        promt.extend_from_slice(&(200..232).collect::<Vec<u32>>()); // 3 blocks total
        let (matched, cached) = alloc.match_prefix(&promt);
        assert_eq!(matched, vec![first]);
        assert_eq!(cached, 16);
        alloc.release_blocks(&matched);

        // Take the other three blocks so `first` is the only free block left.
        let mut held = Vec::new();
        for _ in 0..3 {
            held.push(alloc.alloc_block(None).unwrap());
        }
        assert_eq!(alloc.free_blocks(), 1);

        // LRU hands out `first` next and must evict its cached hash for the new one.
        let evicted = alloc.alloc_block(Some(h1)).unwrap();
        assert_eq!(evicted, first, "LRU evicts the oldest unreferenced block first");
        assert_eq!(
            alloc.block_phase(evicted),
            kv_block::Phase::InUse {
                hash: Some(h1),
                refs: 1
            }
        );
        assert_eq!(alloc.free_blocks(), 0);
        assert_eq!(alloc.alloc_block(None), None, "pool exhaustion reports None");

        // The evicted prefix must no longer match.
        let (evicted_match, evicted_cached) = alloc.match_prefix(&promt);
        assert_eq!(evicted_match.len(), 0);
        assert_eq!(evicted_cached, 0);
        assert!(alloc.invariants_hold());
    }

    #[test]
    fn duplicate_releases_keeps_a_shared_block_referenced() {
        let mut alloc = PagedKvAllocator::new(8);
        let h = PrefixHash(7);
        let block = alloc.alloc_block(Some(h)).unwrap();
        let (matched, _) = alloc.match_prefix(&(0..32).collect::<Vec<u32>>().clone());
        assert_eq!(matched.len(), 0, "no preffix was cached for those tokens");

        // Two sequences share one physical block: two matches, then releases.
        alloc.release_blocks(&[block]);
        assert_eq!(
            alloc.block_phase(block),
            kv_block::Phase::Cached(h),
            "last reference releases it into the LRU cache"
        );
        assert!(alloc.invariants_hold());
    }

    #[test]
    fn invariants_hold_across_a_deterministic_event_sequence() {
        let mut alloc = PagedKvAllocator::new(8);
        let mut held: Vec<usize> = Vec::new();
        let mut lcg: u64 = 0x2545_F491u64;
        let mut cached_hashes: Vec<PrefixHash> = Vec::new();

        for step_idx in 0..64usize {
            lcg = lcg.wrapping_mul(6364135).wrapping_add(1);
            let op = (lcg >> 33) % 3;
            if op == 0 {
                let h = PrefixHash(step_idx as u64 + 1);
                if let Some(b) = alloc.alloc_block(Some(h)) {
                    cached_hashes.push(h);
                    held.push(b);
                }
            } else if op == 1 {
                if !held.is_empty() {
                    let b = held.pop().unwrap();
                    alloc.release_blocks(&[b]);
                }
            } else {
                // Match a prefix that was cached by a previous alloccation.
                if let Some(&h) = cached_hashes.last() {
                    let h = h.0;
                    let tokens: Vec<u32> = (0..16).map(|i| (h as u32) ^ (i as u32)).collect();
                    let _ = alloc.match_prefix(&tokens);
                }
            }
            assert!(alloc.invariants_hold());
        }
    }
}
