//! Content-addressed prefix-cached paged MLA KV block allocator for coding-agent workloads.
//!
//! DeepSeek-V4.1-Flash only stores compressed latent KV at 4 source layers (`[2, 8, 14, 20]`,
//! `head_dim = 512`) plus a 128-token sliding window ring per layer. That makes KV cache
//! extraordinarily compact (~2 KiB/token in FP8 across the entire 40-layer model!), allowing
//! huge shared-prefix concurrency across 24+ concurrent coding agents.

use std::collections::{HashMap, VecDeque};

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
    ref_count: u32,
    prefix_hash: Option<PrefixHash>,
}

/// Paged KV block table with LRU prefix cache eviction.
pub struct PagedKvAllocator {
    blocks: Vec<BlockEntry>,
    free_list: VecDeque<usize>,
    prefix_index: HashMap<PrefixHash, usize>,
    pub cache_hits: u64,
    pub cache_misses: u64,
}

impl PagedKvAllocator {
    pub fn new(num_blocks: usize) -> Self {
        let mut blocks = Vec::with_capacity(num_blocks);
        let mut free_list = VecDeque::with_capacity(num_blocks);
        for id in 0..num_blocks {
            blocks.push(BlockEntry {
                ref_count: 0,
                prefix_hash: None,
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
                let entry = &mut self.blocks[block_id];
                if entry.ref_count == 0 {
                    // Remove from LRU free list when resurrected
                    if let Some(pos) = self.free_list.iter().position(|&id| id == block_id) {
                        self.free_list.remove(pos);
                    }
                }
                entry.ref_count += 1;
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
        let entry = &mut self.blocks[block_id];
        if let Some(old_hash) = entry.prefix_hash.take() {
            if self.prefix_index.get(&old_hash) == Some(&block_id) {
                self.prefix_index.remove(&old_hash);
            }
        }
        entry.ref_count = 1;
        entry.prefix_hash = prefix_hash;
        if let Some(h) = prefix_hash {
            self.prefix_index.insert(h, block_id);
        }
        Some(block_id)
    }

    /// Release all blocks owned by a completed sequence (keeping their prefix hash entries
    /// cached on the LRU free list for future concurrent agentic turns!).
    pub fn release_blocks(&mut self, block_ids: &[usize]) {
        for &block_id in block_ids {
            let entry = &mut self.blocks[block_id];
            debug_assert!(entry.ref_count > 0);
            entry.ref_count -= 1;
            if entry.ref_count == 0 {
                self.free_list.push_back(block_id);
            }
        }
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
    }
}
