//! Bound optional host copies independently of the live KV allocation.
use super::prefix_disk::{PREFIX_DISK_BYTES, PrefixDisk};
use super::prefix_words::Chunk;
use super::{
    COMP_STATE_RING, MAX_PREFIX_SNAPSHOT_BYTES, MAX_PREFIX_SNAPSHOTS,
    MAX_PREFIX_WIN_BLOCKS_PER_SNAP, MAX_WIN_BOUNCE_SLOTS, PREFIX_WIN_BLOCK, PrefixSnapshot,
    PrefixWords, RigModelRunner, WINDOW_RING_CAP, WindowBlock, ds41,
};

// Reserve Linux memory for active requests and non-cache work on the zero-swap rig.
const PREFIX_HOST_HEADROOM: usize = 6 * 1024 * 1024 * 1024;

// A snapshot worth moving to NVMe holds more RAM than its compressor states and logits.
const SPILL_MIN_BYTES: usize = 16 * 1024 * 1024;

/// What [`RigModelRunner::make_host_room`] may do once moving snapshots to `NVMe` is not enough.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RoomPolicy {
    /// A new snapshot copy is optional: with the tier, save it to disk instead.
    KeepSnapshots,
    /// Pinned KV for an admitted request: drop the oldest RAM snapshots.
    DropSnapshots,
}

// gdp: law allocations stay within available memory: result <= available
// gdp: law a depleted reserve admits no copy: available <= reserved implies result == 0
// gdp: law a funded reserve remains available: available >= reserved implies result + reserved == available
pub(super) fn prefix_copy_budget(available: usize, reserved: usize) -> usize {
    available.saturating_sub(reserved)
}

/// Earlier window pages accelerate arbitrary branch points. The snapshot's
/// complete tail ring and compressor states remain usable after pages are dropped.
fn discard_window_tail(
    blocks: &mut Vec<std::sync::Arc<WindowBlock>>,
    bytes: &mut usize,
    excess: usize,
) -> usize {
    let mut reclaimed = 0;
    while reclaimed < excess {
        let Some(block) = blocks.pop() else { break };
        reclaimed += block.approx_bytes;
    }
    *bytes -= reclaimed;
    reclaimed
}

fn earlier_revision(saved: &[u32], incoming: &[u32]) -> bool {
    // Prompt extensions can replace the question at the end of a ledger.
    // Compare exact tokens outside that tail before preferring this eviction.
    let shared = saved.len().saturating_sub(ds41::SLIDING_WINDOW);
    shared >= ds41::SLIDING_WINDOW
        && saved.len() <= incoming.len()
        && incoming.starts_with(&saved[..shared])
}

/// Shared BF16 chunks and `Arc<WindowBlock>` pages count once while at least one cached snapshot owns them.
fn excess_bytes(cache: &[PrefixSnapshot], incoming: &PrefixSnapshot) -> usize {
    let snapshots = cache.iter().chain(std::iter::once(incoming));
    let logical: usize = snapshots.clone().map(|snap| snap.approx_bytes).sum();
    if logical <= MAX_PREFIX_SNAPSHOT_BYTES {
        return 0;
    }
    let mut seen_words = std::collections::HashSet::new();
    let mut seen_blocks = std::collections::HashSet::new();
    let mut duplicate_bytes = 0;
    for snap in snapshots {
        for words in snap.compress_kv.iter().chain(&snap.index_k) {
            if let PrefixWords::Chunks(chunks) = words {
                for chunk in chunks {
                    if let Chunk::Ram(chunk) = chunk
                        && !seen_words.insert(chunk.as_ptr())
                    {
                        duplicate_bytes += size_of_val(chunk.as_ref());
                    }
                }
            }
        }
        for block in &snap.window_blocks {
            if !seen_blocks.insert(std::sync::Arc::as_ptr(block)) {
                duplicate_bytes += block.approx_bytes;
            }
        }
    }
    (logical - duplicate_bytes).saturating_sub(MAX_PREFIX_SNAPSHOT_BYTES)
}

/// Fit `incoming` under the RAM cap and the snapshot count. `spill` moves a snapshot's
/// RAM parts to `NVMe` and reports success; it is tried, oldest first, before any window
/// block is discarded or any snapshot dropped.
/// Return freed heap pages to Linux, so `MemAvailable` shows what a spill released.
fn release_freed_heap() {
    // SAFETY: `malloc_trim` only releases free memory that the allocator owns.
    let _ = unsafe { libc::malloc_trim(0) };
}

/// Spill one snapshot, logging a failure. Returns whether its RAM parts moved.
pub(super) fn spill_logged(disk: Option<&mut PrefixDisk>, snap: &mut PrefixSnapshot) -> bool {
    let Some(disk) = disk else {
        return false;
    };
    match disk.spill_snapshot(snap) {
        Ok(()) => true,
        Err(error) => {
            tracing::warn!(%error, "Could not move a prefix snapshot to NVMe");
            false
        }
    }
}

pub(super) fn make_snapshot_space(
    cache: &mut Vec<PrefixSnapshot>,
    incoming: &mut PrefixSnapshot,
    spill: &mut dyn FnMut(&mut PrefixSnapshot) -> bool,
) {
    let mut excess = excess_bytes(cache, incoming);
    if excess > 0 {
        let mut oldest: Vec<usize> = (0..cache.len())
            .filter(|&i| cache[i].approx_bytes > SPILL_MIN_BYTES)
            .collect();
        oldest.sort_unstable_by_key(|&i| cache[i].last_used);
        for idx in oldest {
            if spill(&mut cache[idx]) {
                excess = excess_bytes(cache, incoming);
                if excess == 0 {
                    break;
                }
            }
        }
    }
    if excess > 0 {
        let mut oldest: Vec<usize> = (0..cache.len())
            .filter(|&i| !cache[i].window_blocks.is_empty())
            .collect();
        oldest.sort_unstable_by_key(|&i| cache[i].last_used);
        for idx in oldest {
            let snap = &mut cache[idx];
            discard_window_tail(&mut snap.window_blocks, &mut snap.approx_bytes, excess);
            excess = excess_bytes(cache, incoming);
            if excess == 0 {
                break;
            }
        }
        if excess > 0 {
            discard_window_tail(
                &mut incoming.window_blocks,
                &mut incoming.approx_bytes,
                excess,
            );
            excess = excess_bytes(cache, incoming);
        }
    }
    while !cache.is_empty() && (excess > 0 || cache.len() >= MAX_PREFIX_SNAPSHOTS) {
        let Some((victim, _)) = cache.iter().enumerate().min_by_key(|(_, s)| {
            (
                !earlier_revision(&s.prefix_tokens, &incoming.prefix_tokens),
                s.last_used,
            )
        }) else {
            break;
        };
        cache.swap_remove(victim);
        excess = excess_bytes(cache, incoming);
    }
}

impl RigModelRunner {
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "the flag mirrors whether a draft model is loaded; callers pass has_dspark() directly"
    )]
    pub(super) fn prefix_copy_bytes(&self, len: usize, save_draft: bool, logits: usize) -> usize {
        let compressed_words: usize = (0..4)
            .map(|source| {
                let (kv, index) = self.scratch.prefix_compressed_ranges(source, 0, len);
                kv.len() + index.len()
            })
            .sum();
        let windows = self.layers.len() * len.min(self.scratch.window_ring_cap) * ds41::HEAD_DIM;
        let draft = if save_draft {
            ds41::NUM_MTP_LAYERS * len.min(WINDOW_RING_CAP) * ds41::HEAD_DIM
        } else {
            0
        };
        (compressed_words + windows + draft) * size_of::<u16>()
            + (6 * COMP_STATE_RING * ds41::HEAD_DIM + logits + len) * size_of::<u32>()
    }

    pub(super) fn window_capture_limit(&self, existing: usize, prompt_len: usize) -> usize {
        // With the NVMe tier, blocks that RAM cannot take go to disk as they drain.
        if self.prefix_disk.is_some()
            || prompt_len < PREFIX_WIN_BLOCK
            || existing >= MAX_PREFIX_WIN_BLOCKS_PER_SNAP
        {
            return MAX_PREFIX_WIN_BLOCKS_PER_SNAP;
        }
        let Some(available) = crate::metrics::read_host_ram_available_bytes() else {
            return MAX_PREFIX_WIN_BLOCKS_PER_SNAP;
        };
        let draft = self.has_dspark();
        let per_block = (self.layers.len() + if draft { ds41::NUM_MTP_LAYERS } else { 0 })
            * PREFIX_WIN_BLOCK
            * ds41::HEAD_DIM
            * size_of::<u16>();
        let pending = self.win_bounce.as_ref().map_or(0, |pool| {
            pool.banks.iter().map(|bank| bank.pending.len()).sum()
        });
        let reserved = PREFIX_HOST_HEADROOM
            + self.prefix_copy_bytes(prompt_len, draft, 0)
            + pending * per_block;
        let new_blocks = prefix_copy_budget(crate::nums::len_usize(available), reserved) / per_block.max(1);
        MAX_PREFIX_WIN_BLOCKS_PER_SNAP.min(existing.saturating_add(new_blocks))
    }

    /// Drop the least recently used snapshot that holds more than `min_bytes` of RAM.
    fn evict_oldest_prefix(&mut self, min_bytes: usize) -> bool {
        let Some((index, _)) = self
            .prefix_cache
            .iter()
            .enumerate()
            .filter(|(_, snap)| snap.approx_bytes > min_bytes)
            .min_by_key(|(_, snap)| snap.last_used)
        else {
            return false;
        };
        self.prefix_cache.swap_remove(index);
        true
    }

    /// Whether RAM above the reserve cannot take `bytes` more while the `NVMe` tier exists.
    pub(super) fn prefix_ram_short(&self, bytes: usize) -> bool {
        let Some(disk) = &self.prefix_disk else {
            return false;
        };
        disk.force
            || crate::metrics::read_host_ram_available_bytes().is_some_and(|available| {
                prefix_copy_budget(crate::nums::len_usize(available), PREFIX_HOST_HEADROOM) < bytes
            })
    }

    /// Whether drained window blocks go to the `NVMe` tier: RAM cannot take one more bank.
    pub(super) fn window_blocks_to_disk(&self) -> bool {
        let block_bytes = (self.layers.len() + ds41::NUM_MTP_LAYERS)
            * PREFIX_WIN_BLOCK
            * ds41::HEAD_DIM
            * size_of::<u16>();
        self.prefix_ram_short(MAX_WIN_BOUNCE_SLOTS * block_bytes)
    }

    /// Drop the oldest spilled snapshots while the spill files exceed their disk budget.
    pub(super) fn trim_prefix_disk(&mut self) {
        let Some(disk) = &self.prefix_disk else {
            return;
        };
        // Keep an eighth of the budget free for the next writes, which refuse to exceed it.
        while disk.used_bytes() > PREFIX_DISK_BYTES - PREFIX_DISK_BYTES / 8 {
            let Some((index, _)) = self
                .prefix_cache
                .iter()
                .enumerate()
                .filter(|(_, snap)| snap.on_disk())
                .min_by_key(|(_, snap)| snap.last_used)
            else {
                break;
            };
            self.prefix_cache.swap_remove(index);
        }
    }

    /// Make RAM room for a `bytes` snapshot copy. With the `NVMe` tier, older snapshots move
    /// to disk instead of being dropped, and `false` means "save this one to disk".
    pub(super) fn has_room_for_prefix_copy(&mut self, bytes: usize) -> bool {
        if self.prefix_disk.as_ref().is_some_and(|disk| disk.force) {
            return false;
        }
        self.make_host_room(bytes, PREFIX_HOST_HEADROOM, RoomPolicy::KeepSnapshots)
    }

    /// Free RAM until `bytes` fit above `reserve`: drop idle window buffers, then move the
    /// oldest snapshots to `NVMe`. Without the tier, or under [`RoomPolicy::DropSnapshots`] once
    /// spilling is not enough, drop the oldest snapshots that still hold RAM. Returns whether
    /// `bytes` now fit.
    pub(super) fn make_host_room(&mut self, bytes: usize, reserve: usize, policy: RoomPolicy) -> bool {
        let mut spill_order: Option<Vec<usize>> = None;
        let mut next_spill = 0;
        let mut shortfall = None;
        let mut moved = 0;
        while let Some(available) = crate::metrics::read_host_ram_available_bytes() {
            let budget = prefix_copy_budget(crate::nums::len_usize(available), reserve);
            if bytes <= budget {
                return true;
            }
            let shortfall = *shortfall.get_or_insert(bytes - budget);
            if let Some(pool) = self.win_bounce.as_mut()
                && !pool.free_win_bufs.is_empty()
            {
                pool.free_win_bufs.clear();
                continue;
            }
            if let Some(disk) = self.prefix_disk.as_mut() {
                let order = spill_order.get_or_insert_with(|| {
                    let mut order: Vec<usize> = (0..self.prefix_cache.len())
                        .filter(|&i| self.prefix_cache[i].approx_bytes > SPILL_MIN_BYTES)
                        .collect();
                    order.sort_unstable_by_key(|&i| self.prefix_cache[i].last_used);
                    order
                });
                // A snapshot copy stops once the moved bytes cover the first shortfall: shared
                // blocks and allocator caching can keep MemAvailable from rising, and spilling
                // every snapshot would only add NVMe traffic. Pinned KV must fit, so it goes on.
                if (moved < shortfall || policy == RoomPolicy::DropSnapshots)
                    && let Some(&index) = order.get(next_spill)
                {
                    next_spill += 1;
                    let snap = &mut self.prefix_cache[index];
                    let before = snap.approx_bytes;
                    let started = std::time::Instant::now();
                    if spill_logged(Some(disk), snap) {
                        moved += before.saturating_sub(snap.approx_bytes);
                        let spilled = started.elapsed();
                        release_freed_heap();
                        tracing::debug!(
                            moved_bytes = before.saturating_sub(snap.approx_bytes),
                            available,
                            spill_us = crate::nums::total_u64(spilled.as_micros()),
                            trim_us = crate::nums::total_u64(started.elapsed().saturating_sub(spilled).as_micros()),
                            "Moved an older prefix snapshot to NVMe"
                        );
                    }
                    continue;
                }
                if policy == RoomPolicy::KeepSnapshots {
                    tracing::info!(bytes, available, "Saving prefix snapshot to NVMe: host RAM is below the reserve");
                    return false;
                }
            }
            // With the tier, snapshots that spilled keep only their small states in RAM.
            let min_bytes = if self.prefix_disk.is_some() { SPILL_MIN_BYTES } else { 0 };
            if !self.evict_oldest_prefix(min_bytes) {
                tracing::info!(
                    bytes,
                    available,
                    "Skipped optional prefix snapshot to preserve host headroom"
                );
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::HostWords;
    const GIB: usize = 1 << 30;

    fn snapshot(key: u32, retained: usize, history: usize, last_used: u64) -> PrefixSnapshot {
        let window_blocks = (history > 0)
            .then(|| {
                std::sync::Arc::new(WindowBlock {
                    window_kv: HostWords::Ram(vec![]),
                    mtp_window_kv: None,
                    approx_bytes: history,
                })
            })
            .into_iter()
            .collect();
        PrefixSnapshot {
            prefix_tokens: vec![key; 1024],
            engram_hist: [0; 3],
            logits: None,
            window_kv: HostWords::Ram(vec![]),
            mtp_window_kv: None,
            window_blocks,
            compress_kv: vec![],
            index_k: vec![],
            comp_kv_state: vec![],
            comp_sc_state: vec![],
            ring_written_end: 1024,
            approx_bytes: retained + history,
            last_used,
        }
    }

    #[test]
    fn four_independent_snapshots_fit_by_evicting_optional_branches() {
        let mut cache: Vec<_> = (1..4)
            .map(|k| snapshot(k, GIB, 4 * GIB, k.into()))
            .collect();
        let mut next = snapshot(4, GIB, 4 * GIB, 4);
        make_snapshot_space(&mut cache, &mut next, &mut |_| false);
        cache.push(next);
        assert_eq!(cache.len(), 4);
        assert!(cache[0].window_blocks.is_empty());
        assert_eq!(cache[0].approx_bytes, GIB);
        assert_eq!(
            cache.iter().map(|s| s.approx_bytes).sum::<usize>(),
            MAX_PREFIX_SNAPSHOT_BYTES
        );
    }

    #[test]
    fn spilling_old_snapshots_keeps_every_window_block_and_conversation() {
        let mut cache: Vec<_> = (1..4)
            .map(|k| snapshot(k, GIB, 4 * GIB, k.into()))
            .collect();
        let mut next = snapshot(4, GIB, 4 * GIB, 4);
        let mut spilled = Vec::new();
        make_snapshot_space(&mut cache, &mut next, &mut |snap| {
            spilled.push(snap.prefix_tokens[0]);
            snap.window_blocks.clear();
            snap.approx_bytes = 0;
            true
        });
        // 20 GiB asks for 4 GiB back: the oldest snapshot moves, nothing is dropped.
        assert_eq!(spilled, [1]);
        assert_eq!(cache.len(), 3);
        assert!(cache[1..].iter().all(|s| s.window_blocks.len() == 1));
        assert_eq!(next.window_blocks.len(), 1);
    }

    #[test]
    fn a_revised_long_prompt_keeps_the_other_three_conversations() {
        let mut cache: Vec<_> = (1..=4).map(|k| snapshot(k, 4 * GIB, 0, k.into())).collect();
        let mut next = snapshot(4, 4 * GIB, 0, 5);
        next.prefix_tokens.truncate(990);
        next.prefix_tokens.extend([99; 80]);
        make_snapshot_space(&mut cache, &mut next, &mut |_| false);
        assert_eq!(
            cache.iter().map(|s| s.prefix_tokens[0]).collect::<Vec<_>>(),
            [1, 2, 3]
        );
    }
    #[test]
    fn everystate_conform_prefix_chunk_charge() -> anyhow::Result<()> {
        use std::io::Write;
        use std::sync::Arc;

        // The incoming private payload fills the cap so excess reports the owners' actual bytes.
        let incoming = snapshot(9, MAX_PREFIX_SNAPSHOT_BYTES, 0, 0);
        let shared: Arc<[u16]> = Arc::from([7, 8]);
        let mut cache = Vec::new();
        let path =
            std::env::temp_dir().join(format!("ds-prefix-charge-{}.jsonl", std::process::id()));
        let mut trace = std::fs::File::create(&path)?;
        writeln!(
            trace,
            r#"{{"state":{{"first":false,"second":false,"bytes":0}}}}"#
        )?;
        for (owner, add, expected) in [(0, true, 6), (1, true, 8), (0, false, 6), (1, false, 0)] {
            if add {
                let mut entry = snapshot(owner, 6, 0, owner.into());
                entry
                    .compress_kv
                    .push(PrefixWords::Chunks(vec![Chunk::Ram(Arc::clone(&shared))]));
                cache.push(entry);
            } else {
                cache.retain(|s| s.prefix_tokens[0] != owner);
            }
            let bytes = excess_bytes(&cache, &incoming);
            anyhow::ensure!(bytes == expected, "excess bytes {bytes} != {expected}");
            let holds = |id| cache.iter().any(|s| s.prefix_tokens[0] == id);
            writeln!(
                trace,
                r#"{{"action":"SetOwner","params":[{owner},{add}],"state":{{"first":{},"second":{},"bytes":{bytes}}}}}"#,
                holds(0),
                holds(1)
            )?;
        }
        drop(trace);
        let specs = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../specs");
        let result = std::process::Command::new("everystate")
            .arg("conform")
            .arg("-config")
            .arg(specs.join("PrefixChunkCharge.cfg"))
            .arg("-trace")
            .arg(&path)
            .arg(specs.join("PrefixChunkCharge.tla"))
            .output();
        std::fs::remove_file(path)?;
        let result = result?;
        anyhow::ensure!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        Ok(())
    }

    #[test]
    fn eviction_charges_remaining_owners_and_counts_equal_independent_allocations() {
        use std::sync::Arc;
        let words: Arc<[u16]> = Arc::from([1, 2]);
        let mut first = snapshot(1, 6, 0, 1);
        first
            .compress_kv
            .push(PrefixWords::Chunks(vec![Chunk::Ram(Arc::clone(&words))]));
        let mut second = snapshot(2, 4, 0, 2);
        second.index_k.push(PrefixWords::Chunks(vec![Chunk::Ram(words)]));
        let mut cache = vec![first, second];
        let mut incoming = snapshot(3, MAX_PREFIX_SNAPSHOT_BYTES - 1, 0, 3);
        // Removing the first owner frees only its two private bytes. The four shared bytes
        // are still allocated, so the second owner must also be evicted.
        assert_eq!(excess_bytes(&cache, &incoming), 5);
        make_snapshot_space(&mut cache, &mut incoming, &mut |_| false);
        assert!(cache.is_empty());
        incoming
            .index_k
            .push(PrefixWords::Chunks(vec![Chunk::Ram(Arc::from([1, 2]))]));
        let mut other = snapshot(4, 4, 0, 4);
        other
            .index_k
            .push(PrefixWords::Chunks(vec![Chunk::Ram(Arc::from([1, 2]))]));
        assert_eq!(excess_bytes(&[other], &incoming), 3);
    }

    #[test]
    fn shared_window_blocks_count_once_and_recompute_excess_on_trim() {
        use std::sync::Arc;
        let shared_blk = Arc::new(WindowBlock {
            window_kv: HostWords::Ram(vec![]),
            mtp_window_kv: None,
            approx_bytes: 5 * GIB,
        });
        let unique_blk = Arc::new(WindowBlock {
            window_kv: HostWords::Ram(vec![]),
            mtp_window_kv: None,
            approx_bytes: 4 * GIB,
        });
        let make_shared = |key: u32, last_used: u64| {
            let mut s = snapshot(key, GIB, 0, last_used);
            s.window_blocks.push(Arc::clone(&shared_blk));
            s.approx_bytes += shared_blk.approx_bytes;
            s
        };
        // Four turns sharing one 5 GiB WindowBlock use 4*1 GiB + 5 GiB = 9 GiB physical
        // (< 16 GiB cap), even though logical approx_bytes sums to 24 GiB.
        let mut cache: Vec<_> = (1..=3).map(|k| make_shared(k, k.into())).collect();
        let mut incoming = make_shared(4, 4);
        assert_eq!(excess_bytes(&cache, &incoming), 0);
        make_snapshot_space(&mut cache, &mut incoming, &mut |_| false);
        assert_eq!(cache.len(), 3);
        assert!(cache.iter().all(|s| s.window_blocks.len() == 1));
        assert_eq!(incoming.window_blocks.len(), 1);

        // When physical bytes exceed 16 GiB, trimming a shared block from only the oldest
        // snapshot does not free its physical bytes; make_snapshot_space must keep trimming
        // until the remaining shared owners release it too.
        let mut s1 = snapshot(1, 5 * GIB, 0, 1);
        s1.window_blocks.push(Arc::clone(&shared_blk));
        s1.approx_bytes += shared_blk.approx_bytes;
        let mut s2 = snapshot(2, 5 * GIB, 0, 2);
        s2.window_blocks.push(Arc::clone(&shared_blk));
        s2.approx_bytes += shared_blk.approx_bytes;
        let mut s3 = snapshot(3, 5 * GIB, 0, 3);
        s3.window_blocks.push(Arc::clone(&unique_blk));
        s3.approx_bytes += unique_blk.approx_bytes;
        // Physical total: 3*5 GiB retained + 5 GiB shared + 4 GiB unique = 24 GiB -> excess 8 GiB.
        let mut cache = vec![s1, s2];
        assert_eq!(excess_bytes(&cache, &s3), 8 * GIB);
        make_snapshot_space(&mut cache, &mut s3, &mut |_| false);
        assert_eq!(excess_bytes(&cache, &s3), 0);
        assert_eq!(cache.len(), 2);
        assert!(cache[0].window_blocks.is_empty());
        assert!(cache[1].window_blocks.is_empty());
        assert!(s3.window_blocks.is_empty());
    }
}
