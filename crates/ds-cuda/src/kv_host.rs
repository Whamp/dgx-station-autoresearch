//! Mapped host memory for per-slot caches, pinned only as far as each slot is used.
//!
//! [`SlotPinnedHostBuf`] reserves its whole slot-major address range with `mmap` and pins
//! fixed chunks from the start of each slot with `cudaHostRegister`. The GPUs address a
//! pinned row at its host address, so kernels keep the `slot * slot_len` layout of a
//! [`crate::PinnedHostBuf`]. Pages that are not pinned hold no RAM. Releasing a chunk
//! unregisters it and returns its pages to Linux.

use std::ffi::c_void;
use std::ops::Range;

use anyhow::{Result, bail, ensure};

use crate::{check_cuda, ffi};

/// Bytes pinned or released at a time. 32 MiB divides every compressed-KV slot region at the
/// 256K, 512K and 1M contexts. Registering 32 MiB of 4 KiB pages took 13–15 ms on Gargantua,
/// and at most 19 ms with the page cache filling RAM.
pub const HOST_PIN_CHUNK_BYTES: usize = 32 << 20;
const PAGE_BYTES: usize = 4096;
const CUDA_HOST_REGISTER_PORTABLE: u32 = 1;
const CUDA_HOST_REGISTER_MAPPED: u32 = 2;

/// When a [`SlotPinnedHostBuf`] pins its pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum HostPinning {
    /// Pin every slot completely at construction and never release.
    Eager,
    /// Pin each slot's leading rows when a caller asks, and release them on request.
    OnDemand,
}

/// Chunk arithmetic for equal slots pinned in fixed chunks from each slot's start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SlotChunks {
    slot_bytes: usize,
    chunk_bytes: usize,
}

impl SlotChunks {
    fn new(slot_bytes: usize, chunk_bytes: usize) -> Result<Self> {
        ensure!(
            chunk_bytes > 0 && chunk_bytes.is_multiple_of(PAGE_BYTES),
            "host pin chunk ({chunk_bytes} bytes) must be a nonzero multiple of {PAGE_BYTES}"
        );
        ensure!(
            slot_bytes > 0 && slot_bytes.is_multiple_of(PAGE_BYTES),
            "slot ({slot_bytes} bytes) must be a nonzero multiple of {PAGE_BYTES}"
        );
        Ok(Self { slot_bytes, chunk_bytes })
    }

    /// Chunks that cover the first `bytes` of a slot.
    fn covering(self, bytes: usize) -> usize {
        bytes.min(self.slot_bytes).div_ceil(self.chunk_bytes)
    }

    /// Bytes held by the first `chunks` chunks of a slot.
    fn bytes(self, chunks: usize) -> usize {
        chunks.saturating_mul(self.chunk_bytes).min(self.slot_bytes)
    }

    /// Byte range of chunk `chunk` of slot `slot`, from the start of the buffer.
    fn range(self, slot: usize, chunk: usize) -> Range<usize> {
        let start = slot * self.slot_bytes + chunk * self.chunk_bytes;
        start..start + self.bytes(chunk + 1) - self.bytes(chunk)
    }
}

/// Slot-major BF16 words in mapped host memory, pinned per slot in [`HOST_PIN_CHUNK_BYTES`]
/// chunks.
///
/// Every element is readable from the host: rows that were never pinned or were released read
/// as zero. A GPU may touch only rows inside [`Self::pinned_len`] of their slot.
pub struct SlotPinnedHostBuf {
    mapping: *mut c_void,
    mapping_bytes: usize,
    ptr: *mut u16,
    slot_len: usize,
    chunks: SlotChunks,
    pinned_chunks: Vec<usize>,
    pinning: HostPinning,
}

// SAFETY: The mapping and its registrations have a single owner, and CUDA host registrations can
// be released from any thread.
unsafe impl Send for SlotPinnedHostBuf {}
// SAFETY: Shared borrows expose only reads of initialized words. Writing through a GPU requires
// unsafe FFI code whose caller orders it.
unsafe impl Sync for SlotPinnedHostBuf {}

impl std::fmt::Debug for SlotPinnedHostBuf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlotPinnedHostBuf")
            .field("slots", &self.pinned_chunks.len())
            .field("slot_len", &self.slot_len)
            .field("pinning", &self.pinning)
            .field("pinned_bytes", &self.pinned_bytes())
            .finish_non_exhaustive()
    }
}

impl SlotPinnedHostBuf {
    /// Reserve `slots` slots of `slot_len` zeroed words. [`HostPinning::Eager`] pins them
    /// all now; [`HostPinning::OnDemand`] pins nothing until [`Self::pin_prefix`].
    ///
    /// # Errors
    /// Returns an error when a slot is empty or not a whole number of 4 KiB pages, when the
    /// address range cannot be reserved, or when eager pinning fails.
    pub fn new(slots: usize, slot_len: usize, pinning: HostPinning) -> Result<Self> {
        let slot_bytes = slot_len
            .checked_mul(size_of::<u16>())
            .ok_or_else(|| anyhow::anyhow!("host KV slot size overflows"))?;
        let chunks = SlotChunks::new(slot_bytes, HOST_PIN_CHUNK_BYTES)?;
        let total = slots
            .checked_mul(slot_bytes)
            .filter(|&bytes| bytes > 0 && isize::try_from(bytes).is_ok())
            .ok_or_else(|| anyhow::anyhow!("host KV size is zero or overflows"))?;
        let mapping_bytes = total;
        // SAFETY: An anonymous private mapping with a null hint aliases no existing memory.
        // NORESERVE commits no RAM: only pages that are touched or pinned take memory.
        let mapping = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                mapping_bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if mapping == libc::MAP_FAILED {
            bail!(
                "could not reserve {mapping_bytes} bytes of host KV address space: {}",
                std::io::Error::last_os_error()
            );
        }
        // SAFETY: The range is this new mapping. The advice changes only how pages are backed.
        let advised = unsafe { libc::madvise(mapping, mapping_bytes, libc::MADV_NOHUGEPAGE) };
        // Pin 4 KiB pages even when THP is set to "always". With the page cache filling RAM,
        // registering 32 MiB of huge pages took a median 33-36 ms and up to 300 ms while the
        // kernel compacted memory, against 13-19 ms for 4 KiB pages. Huge pages gave the GPUs
        // no faster reads here (26.25 vs 26.24 GB/s, no IOMMU). The advice is only a hint.
        let _ = advised;
        let mut buf = Self {
            mapping,
            mapping_bytes,
            ptr: mapping.cast::<u16>(),
            slot_len,
            chunks,
            pinned_chunks: vec![0; slots],
            pinning,
        };
        if pinning == HostPinning::Eager {
            for slot in 0..slots {
                buf.pin_prefix(slot, slot_len)?;
            }
        }
        Ok(buf)
    }

    /// How this buffer pins its pages.
    pub fn pinning(&self) -> HostPinning {
        self.pinning
    }

    /// Words per slot.
    pub fn slot_len(&self) -> usize {
        self.slot_len
    }

    /// Leading words of `slot` that a GPU may read and write. Out-of-range slots have none.
    pub fn pinned_len(&self, slot: usize) -> usize {
        self.pinned_chunks
            .get(slot)
            .map_or(0, |&chunks| self.chunks.bytes(chunks) / size_of::<u16>())
    }

    /// Bytes that [`Self::pin_prefix` would newly pin to cover the first `len` words of
    /// `slot`.
    pub fn pin_cost(&self, slot: usize, len: usize) -> usize {
        let pinned = self.pinned_chunks.get(slot).copied().unwrap_or(0);
        let wanted = self.chunks.covering(len.saturating_mul(size_of::<u16>()));
        self.chunks
            .bytes(wanted)
            .saturating_sub(self.chunks.bytes(pinned))
    }

    /// Bytes that [`Self::release_beyond`] would release for the same arguments.
    pub fn release_gain(&self, slot: usize, len: usize) -> usize {
        if self.pinning == HostPinning::Eager {
            return 0;
        }
        let pinned = self.pinned_chunks.get(slot).copied().unwrap_or(0);
        let keep = self.chunks.covering(len.saturating_mul(size_of::<u16>()));
        self.chunks
            .bytes(pinned)
            .saturating_sub(self.chunks.bytes(keep))
    }

    /// Bytes pinned over all slots.
    pub fn pinned_bytes(&self) -> usize {
        self.pinned_chunks
            .iter()
            .map(|&chunks| self.chunks.bytes(chunks))
            .sum()
    }

    /// Pin whole chunks until the first `len` words of `slot` are pinned, and return the bytes
    /// newly pinned. Pinning faults in and zeroes pages that were never touched.
    ///
    /// # Errors
    /// Returns an error for an invalid slot or length, when CUDA cannot register a chunk, or when
    /// CUDA maps a chunk at a device address other than its host address. Chunks pinned before
    /// the failure stay pinned and counted.
    pub fn pin_prefix(&mut self, slot: usize, len: usize) -> Result<usize> {
        ensure!(
            slot < self.pinned_chunks.len() && len <= self.slot_len,
            "host KV pin of {len} words in slot {slot} exceeds {} slots of {} words",
            self.pinned_chunks.len(),
            self.slot_len
        );
        let before = self.chunks.bytes(self.pinned_chunks[slot]);
        let wanted = self.chunks.covering(len * size_of::<u16>());
        while self.pinned_chunks[slot] < wanted {
            self.register_chunk(slot, self.pinned_chunks[slot])?;
            self.pinned_chunks[slot] += 1;
        }
        Ok(self.chunks.bytes(self.pinned_chunks[slot]).saturating_sub(before))
    }

    /// Unpin the chunks of `slot` past those covering its first `len` words, return their pages
    /// to Linux, and return the bytes released. Released words read as zero. Eager buffers keep
    /// every chunk and release nothing.
    ///
    /// The caller must first finish every GPU operation that reads or writes the released rows.
    ///
    /// # Errors
    /// Returns an error for an invalid slot, or when CUDA cannot unregister a chunk. Chunks still
    /// registered stay counted as pinned.
    pub fn release_beyond(&mut self, slot: usize, len: usize) -> Result<usize> {
        ensure!(
            slot < self.pinned_chunks.len(),
            "host KV release in slot {slot} exceeds {} slots",
            self.pinned_chunks.len()
        );
        if self.pinning == HostPinning::Eager {
            return Ok(0);
        }
        let keep = self.chunks.covering(len.saturating_mul(size_of::<u16>()));
        let pinned = self.pinned_chunks[slot];
        if pinned <= keep {
            return Ok(0);
        }
        while self.pinned_chunks[slot] > keep {
            let chunk = self.pinned_chunks[slot] - 1;
            let range = self.chunks.range(slot, chunk);
            check_cuda(
                // SAFETY: This chunk was registered by `register_chunk` at this address and is
                // still counted as pinned, so this is its only unregistration.
                unsafe { ffi::cuda_host_unregister(self.ptr.cast::<u8>().wrapping_add(range.start).cast()) },
                "cudaHostUnregister",
            )?;
            self.pinned_chunks[slot] = chunk;
        }
        let start = self.chunks.range(slot, keep).start;
        let end = self.chunks.range(slot, pinned - 1).end;
        // SAFETY: `start..end` covers whole released chunks inside this slot of the mapping.
        // No registration covers them any more, and `&mut self` excludes Rust borrows; the
        // pages read as zero afterwards.
        let advised = unsafe {
            libc::madvise(self.ptr.cast::<u8>().wrapping_add(start).cast(), end - start, libc::MADV_DONTNEED)
        };
        ensure!(
            advised == 0,
            "could not return released host KV pages to Linux: {}",
            std::io::Error::last_os_error()
        );
        Ok(end - start)
    }

    fn register_chunk(&self, slot: usize, chunk: usize) -> Result<()> {
        let range = self.chunks.range(slot, chunk);
        let host = self.ptr.cast::<u8>().wrapping_add(range.start).cast::<c_void>();
        check_cuda(
            // SAFETY: `host` starts a page-aligned, unregistered chunk of `range.len()` bytes
            // inside this live mapping. Registration pins it for every device and maps it into the
            // unified address space until `release_beyond` or `drop` unregisters it.
            unsafe {
                ffi::cuda_host_register(
                    host,
                    range.len(),
                    CUDA_HOST_REGISTER_PORTABLE | CUDA_HOST_REGISTER_MAPPED,
                )
            },
            "cudaHostRegister",
        )?;
        let mut device = std::ptr::null_mut();
        let mapped = check_cuda(
            // SAFETY: `host` was just registered as mapped; CUDA writes its device address to the
            // live local `device`.
            unsafe { ffi::cuda_host_get_device_pointer(&raw mut device, host, 0) },
            "cudaHostGetDevicePointer",
        );
        if mapped.is_err() || device != host {
            // SAFETY: The chunk was registered above and is not yet counted, so this is its only
            // unregistration.
            let _ = unsafe { ffi::cuda_host_unregister(host) };
            mapped?;
            bail!("CUDA mapped pinned host KV at {device:p}, not at its host address {host:p}");
        }
        Ok(())
    }

    /// Host pointer to the first word, also the device pointer of every pinned row.
    #[inline]
    pub fn as_ptr(&self) -> *const u16 {
        self.ptr
    }

    /// Mutable host pointer to the first word, also the device pointer of every pinned row.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u16 {
        self.ptr
    }

    /// Borrow every word. Words outside the pinned rows read as zero.
    #[inline]
    pub fn as_slice(&self) -> &[u16] {
        // SAFETY: `ptr` starts `len()` aligned words of this live, readable and writable
        // anonymous mapping. Untouched or released pages read as zero, a valid `u16`. The shared
        // borrow blocks Rust writes; GPU writes need unsafe FFI whose caller orders them.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len()) }
    }

    /// Mutably borrow every word. Writing outside the pinned rows takes RAM that
    /// [`Self::pinned_bytes`] does not count, so callers write only pinned rows.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u16] {
        // SAFETY: As in `as_slice`; the mutable borrow makes this the only Rust access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len()) }
    }

    /// Words over all slots.
    #[inline]
    pub fn len(&self) -> usize {
        self.pinned_chunks.len() * self.slot_len
    }

    /// Whether the buffer holds no words. Construction rejects empty buffers.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Drop for SlotPinnedHostBuf {
    fn drop(&mut self) {
        for (slot, &chunks) in self.pinned_chunks.iter().enumerate() {
            for chunk in 0..chunks {
                let range = self.chunks.range(slot, chunk);
                // SAFETY: Each counted chunk was registered once at this address and is
                // unregistered only here.
                let _ = unsafe {
                    ffi::cuda_host_unregister(self.ptr.cast::<u8>().wrapping_add(range.start).cast())
                };
            }
        }
        // SAFETY: `mapping` and `mapping_bytes` describe this value's own mapping, whose
        // registrations were all removed above. No borrow outlives `self`.
        let _ = unsafe { libc::munmap(self.mapping, self.mapping_bytes) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;

    #[test]
    fn compressed_kv_slots_split_into_whole_chunks_at_every_context() {
        // Rows of 512 BF16 words take 1 KiB, so a slot of R rows takes R KiB.
        for (rows, chunks) in [(128 * 1024, 4), (256 * 1024, 8), (512 * 1024, 16), (1024 * 1024, 32)] {
            let layout = SlotChunks::new(rows * 1024, HOST_PIN_CHUNK_BYTES).unwrap();
            assert_eq!(layout.covering(usize::MAX), chunks);
            assert_eq!(layout.bytes(chunks), rows * 1024);
        }
    }

    #[test]
    fn covering_rounds_up_to_whole_chunks_and_stops_at_the_slot() {
        let layout = SlotChunks::new(96 * MIB, 32 * MIB).unwrap();
        assert_eq!(layout.covering(0), 0);
        assert_eq!(layout.covering(1), 1);
        assert_eq!(layout.covering(32 * MIB), 1);
        assert_eq!(layout.covering(32 * MIB + 1), 2);
        assert_eq!(layout.covering(500 * MIB), 3);
    }

    #[test]
    fn ranges_tile_each_slot_without_gaps_and_shorten_the_last_chunk() {
        let layout = SlotChunks::new(80 * MIB, 32 * MIB).unwrap();
        assert_eq!(layout.covering(usize::MAX), 3);
        assert_eq!(layout.range(0, 0), 0..32 * MIB);
        assert_eq!(layout.range(0, 2), 64 * MIB..80 * MIB);
        assert_eq!(layout.range(1, 0), 80 * MIB..112 * MIB);
        assert_eq!(layout.range(1, 2), 144 * MIB..160 * MIB);
        assert_eq!(layout.bytes(3), 80 * MIB);
    }

    #[test]
    fn slots_and_chunks_must_be_whole_pages() {
        assert!(SlotChunks::new(1000, HOST_PIN_CHUNK_BYTES).is_err());
        assert!(SlotChunks::new(0, HOST_PIN_CHUNK_BYTES).is_err());
        assert!(SlotChunks::new(PAGE_BYTES, 1000).is_err());
    }

    /// Needs a CUDA device: pins, reads through the GPU address, and releases.
    #[test]
    fn on_demand_pins_grow_release_and_zero_released_rows() {
        let slot_len = 48 * MIB / size_of::<u16>();
        let mut buf = SlotPinnedHostBuf::new(2, slot_len, HostPinning::OnDemand).unwrap();
        assert_eq!(buf.pinned_bytes(), 0);
        assert_eq!(buf.pin_cost(1, 1), 32 * MIB);
        assert_eq!(buf.pin_prefix(1, 1).unwrap(), 32 * MIB);
        assert_eq!(buf.pinned_len(1), 32 * MIB / 2);
        assert_eq!(buf.pin_cost(1, slot_len), 16 * MIB);
        assert_eq!(buf.pin_prefix(1, slot_len).unwrap(), 16 * MIB);
        assert_eq!(buf.pinned_bytes(), 48 * MIB);
        assert_eq!(buf.release_gain(1, 1), 16 * MIB);
        assert_eq!(buf.release_gain(1, slot_len), 0);
        let last = 2 * slot_len - 1;
        buf.as_mut_slice()[last] = 0xbeef;
        let first_row = slot_len;
        buf.as_mut_slice()[first_row] = 0x1234;
        assert_eq!(buf.release_beyond(1, 1).unwrap(), 16 * MIB);
        assert_eq!(buf.as_slice()[last], 0, "released words read as zero");
        assert_eq!(buf.as_slice()[first_row], 0x1234, "kept chunk keeps its data");
        assert_eq!(buf.pinned_bytes(), 32 * MIB);
        assert_eq!(buf.release_beyond(1, 0).unwrap(), 32 * MIB);
        assert_eq!(buf.pinned_bytes(), 0);
        assert!(buf.pin_prefix(2, 1).is_err());
        assert!(buf.pin_prefix(0, slot_len + 1).is_err());
    }

    /// Needs a CUDA device.
    #[test]
    fn eager_buffers_pin_everything_and_never_release() {
        let slot_len = 32 * MIB / size_of::<u16>();
        let mut buf = SlotPinnedHostBuf::new(2, slot_len, HostPinning::Eager).unwrap();
        assert_eq!(buf.pinned_bytes(), 64 * MIB);
        assert_eq!(buf.release_gain(0, 0), 0);
        assert_eq!(buf.release_beyond(0, 0).unwrap(), 0);
        assert_eq!(buf.pinned_bytes(), 64 * MIB);
    }
}
