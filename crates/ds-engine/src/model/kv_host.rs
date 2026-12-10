//! Pin each slot's compressed KV in host RAM only as far as its request needs.
//!
//! On the four-GPU pipeline the compressed KV of every slot lives in mapped host memory that is
//! pinned on demand (`ds_cuda::SlotPinnedHostBuf`). The scheduler reserves a slot's rows when
//! it admits a request (`reserve_slot_kv`), and every GPU pass checks its rows first
//! (`pin_kv_rows`), so a GPU never touches an unpinned page. `DS_GGUF_EAGER_KV=1` pins every
//! slot at load instead.

use anyhow::{Result, ensure};
use ds_cuda::{HostPinning, check_cuda, ffi};

use super::prefix_budget::{RoomPolicy, prefix_copy_budget};
use super::{MAX_RUNNER_TOKENS, RigModelRunner, ScratchBuffers};
use crate::scheduler::SlotKvHost;

/// Host RAM left available after pinning KV, for Engram staging, snapshot copies and other
/// transient allocations on the zero-swap rig.
pub(super) const KV_HOST_HEADROOM: usize = 3 << 30;

/// Tokens per compressed row: sources 0 to 2 compress two tokens per row, source 3 one.
const fn tokens_per_row(source: usize) -> usize {
    if source < 3 { 2 } else { 1 }
}

/// Whether available RAM stays above [`KV_HOST_HEADROOM`] after pinning `bytes` more.
fn kv_fits(bytes: usize) -> bool {
    crate::metrics::read_host_ram_available_bytes().is_none_or(|available| {
        prefix_copy_budget(crate::nums::len_usize(available), KV_HOST_HEADROOM) >= bytes
    })
}

impl ScratchBuffers {
    pub(super) fn kv_on_demand(&self) -> bool {
        self.compress_kv
            .first()
            .is_some_and(|buf| buf.pinning() == HostPinning::OnDemand)
    }

    /// Words of `source` that hold positions `0..tokens` of one slot.
    fn kv_words(&self, source: usize, tokens: usize) -> usize {
        tokens
            .div_ceil(tokens_per_row(source))
            .min(self.compress_max_lens[source])
            * self.kv_format.compressed_row_words()
    }

    /// Leading positions of `slot` whose compressed rows are pinned in every source.
    pub(super) fn slot_kv_tokens(&self, slot: usize) -> usize {
        self.compress_kv
            .iter()
            .enumerate()
            .map(|(source, buf)| {
                let rows = buf.pinned_len(slot) / self.kv_format.compressed_row_words();
                if rows >= self.compress_max_lens[source] {
                    self.max_seq_len
                } else {
                    rows * tokens_per_row(source)
                }
            })
            .min()
            .unwrap_or(self.max_seq_len)
    }

    /// Bytes that pinning positions `0..tokens` of `slot` would add.
    pub(super) fn kv_pin_cost(&self, slot: usize, tokens: usize) -> usize {
        self.compress_kv
            .iter()
            .enumerate()
            .map(|(source, buf)| buf.pin_cost(slot, self.kv_words(source, tokens)))
            .sum()
    }

    /// Bytes that releasing all of `slot` would free.
    fn kv_release_gain(&self, slot: usize) -> usize {
        self.compress_kv.iter().map(|buf| buf.release_gain(slot, 0)).sum()
    }

    fn pin_slot_kv(&mut self, slot: usize, tokens: usize) -> Result<()> {
        for source in 0..self.compress_kv.len() {
            let words = self.kv_words(source, tokens);
            self.compress_kv[source].pin_prefix(slot, words)?;
        }
        Ok(())
    }

    /// Release every pinned row of `slot`. The caller must first finish all GPU work on it.
    fn release_slot_kv(&mut self, slot: usize) -> Result<()> {
        for buf in &mut self.compress_kv {
            buf.release_beyond(slot, 0)?;
        }
        Ok(())
    }

    /// Host RAM pinned for compressed KV over all slots.
    pub(super) fn kv_pinned_bytes(&self) -> usize {
        self.compress_kv
            .iter()
            .map(ds_cuda::SlotPinnedHostBuf::pinned_bytes)
            .sum()
    }

    /// Host bytes of one full-context slot's compressed KV.
    fn kv_slot_bytes(&self) -> usize {
        (0..self.compress_kv.len())
            .map(|source| self.kv_words(source, self.max_seq_len) * size_of::<u16>())
            .sum()
    }

    /// Refuse to serve when RAM left after loading cannot pin one full-context request.
    ///
    /// # Errors
    /// Returns an error when available RAM is below one full slot plus the reserve.
    pub(super) fn check_full_request_fits(&self) -> Result<()> {
        if !self.kv_on_demand() {
            return Ok(());
        }
        let slot = self.kv_slot_bytes();
        let Some(available) = crate::metrics::read_host_ram_available_bytes() else {
            return Ok(());
        };
        let available = crate::nums::len_usize(available);
        ensure!(
            available >= slot + KV_HOST_HEADROOM,
            "after loading weights, host RAM has {:.1} GiB available, but one full {}-token request needs {:.1} GiB of pinned KV plus a {} GiB reserve. Lower the context length or free host RAM.",
            crate::nums::size_f64(available) / f64::from(1u32 << 30),
            self.max_seq_len,
            crate::nums::size_f64(slot) / f64::from(1u32 << 30),
            KV_HOST_HEADROOM >> 30,
        );
        Ok(())
    }
}

impl RigModelRunner {
    pub(super) fn publish_kv_pinned(&self) {
        if let Some(metrics) = &self.metrics {
            metrics.kv_host_pinned_bytes.store(
                crate::nums::count_u64(self.scratch.kv_pinned_bytes()),
                std::sync::atomic::Ordering::Relaxed,
            );
        }
    }

    /// Finish all GPU work before rows are unpinned.
    fn quiesce_gpus(&mut self) -> Result<()> {
        self.flush_async_prefill()?;
        let mut current = 0i32;
        check_cuda(
            // SAFETY: CUDA writes the calling thread's device ordinal to the live local.
            unsafe { ffi::ds_cuda_get_device(&raw mut current) },
            "cudaGetDevice",
        )?;
        for gpu in 0..ds_config::hw::NUM_GPUS {
            self.device.set_device(gpu)?;
            // SAFETY: Waits for all queued work on the selected device; takes no pointers.
            check_cuda(unsafe { ffi::ds_cuda_device_sync() }, "cudaDeviceSynchronize")?;
        }
        self.device.set_device(usize::try_from(current)?)
    }

    /// Pin the KV rows of every `(slot, position)` before a GPU pass touches them. Admission
    /// normally reserved them already; this also covers callers that drive the runner directly.
    ///
    /// # Errors
    /// Returns an error when host RAM cannot hold the missing rows, or pinning fails.
    pub(super) fn pin_kv_rows(&mut self, rows: impl IntoIterator<Item = (usize, usize)>) -> Result<()> {
        if !self.scratch.kv_on_demand() {
            return Ok(());
        }
        let mut wanted = [0usize; MAX_RUNNER_TOKENS];
        for (slot, position) in rows {
            if let Some(tokens) = wanted.get_mut(slot) {
                *tokens = (*tokens).max(position + 1);
            }
        }
        for (slot, &tokens) in wanted.iter().enumerate() {
            if tokens == 0 || self.scratch.slot_kv_tokens(slot) >= tokens {
                continue;
            }
            let bytes = self.scratch.kv_pin_cost(slot, tokens);
            ensure!(
                kv_fits(bytes),
                "host RAM cannot pin {bytes} more bytes of KV for slot {slot} through position {}: it would drop below the {} GiB reserve",
                tokens - 1,
                KV_HOST_HEADROOM >> 30
            );
            let pinned = self.scratch.pin_slot_kv(slot, tokens);
            self.publish_kv_pinned();
            pinned?;
        }
        Ok(())
    }

    /// Check, without pinning, that positions `0..tokens` of `slot` are pinned.
    ///
    /// # Errors
    /// Returns an error when any of those rows is not pinned.
    pub(super) fn ensure_kv_pinned(&self, slot: usize, tokens: usize) -> Result<()> {
        ensure!(
            self.scratch.slot_kv_tokens(slot) >= tokens,
            "KV slot {slot} has {} pinned positions, but this pass reads {tokens}",
            self.scratch.slot_kv_tokens(slot)
        );
        Ok(())
    }
}

impl SlotKvHost for RigModelRunner {
    fn reserve_slot_kv(&mut self, slot: usize, tokens: usize, busy_slots: &[usize]) -> Result<bool> {
        ensure!(
            slot < self.scratch.max_batch,
            "KV slot {slot} is outside the {} reserved slots",
            self.scratch.max_batch
        );
        if !self.scratch.kv_on_demand() {
            return Ok(true);
        }
        let tokens = tokens.min(self.scratch.max_seq_len);
        // A slot keeps rows pinned beyond this request until it is idle and RAM runs short:
        // releasing them would stall every running stream on a GPU sync, and the rows cost
        // no more than eager pinning.
        let need = self.scratch.kv_pin_cost(slot, tokens);
        let short = need > 0 && !kv_fits(need);
        let idle: Vec<usize> = (0..self.scratch.max_batch)
            .filter(|&other| {
                other != slot
                    && !busy_slots.contains(&other)
                    && self.scratch.kv_release_gain(other) > 0
            })
            .collect();
        if short && !idle.is_empty() {
            let started = std::time::Instant::now();
            let before = self.scratch.kv_pinned_bytes();
            self.quiesce_gpus()?;
            let mut released = Ok(());
            for &other in &idle {
                released = released.and_then(|()| self.scratch.release_slot_kv(other));
            }
            self.publish_kv_pinned();
            released?;
            tracing::info!(
                slot,
                idle_slots = idle.len(),
                bytes = before.saturating_sub(self.scratch.kv_pinned_bytes()),
                ms = started.elapsed().as_secs_f64() * 1000.0,
                "Released idle slot KV"
            );
        }
        if short
            && !kv_fits(need)
            && !self.make_host_room(need, KV_HOST_HEADROOM, RoomPolicy::DropSnapshots)
        {
            tracing::debug!(slot, tokens, need, "Request waits: host RAM cannot pin its KV yet");
            return Ok(false);
        }
        let started = std::time::Instant::now();
        let pinned = self.scratch.pin_slot_kv(slot, tokens);
        self.publish_kv_pinned();
        pinned?;
        if need > 0 {
            tracing::info!(
                slot,
                tokens,
                bytes = need,
                ms = started.elapsed().as_secs_f64() * 1000.0,
                kv_host_pinned_bytes = self.scratch.kv_pinned_bytes(),
                "Pinned slot KV"
            );
        }
        Ok(true)
    }
}
