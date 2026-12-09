//! Zero-churn bump arenas implementing Rust 1.100's stable [`std::alloc::Allocator`] trait.
//!
//! Tuned for AMD Threadripper PRO 3945WX Zen 2 (64-byte cache lines, 4 KiB Linux pages on `server60`).
//! Used across the inference stack for:
//! - Per-step GPU scheduling metadata, Engram hash staging, KV page tables (`StepArena`)
//! - Per-request direct DeepSeek-V4.1 prompt formatting (`ArenaString<'a>`)
//! - Reusable concurrent request arenas (`ArenaPool`)

use std::alloc::{AllocError, Allocator, Layout};
use std::cell::Cell;
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::slice;
use std::sync::Arc;

use parking_lot::Mutex;

/// Round arena backing allocations to 64 KiB increments.
pub const SLAB_ALIGN: usize = 64 * 1024;

/// Transparent huge page advice applied to a fresh `mmap` backing.
#[derive(Clone, Copy)]
enum PageAdvice {
    /// `MADV_HUGEPAGE`: prefer transparent huge pages.
    Huge,
    /// `MADV_NOHUGEPAGE`: keep base pages so first touch never compacts.
    Base,
}

/// A contiguous bump-allocated memory arena implementing [`std::alloc::Allocator`] on `&BumpArena`.
///
/// Designed for single-owner per-step or per-request hot paths:
/// - Allocation is a single pointer bump (no locks, no syscalls).
/// - `grow` on the tip allocation extends in-place without copying!
/// - `reset()` reclaims the entire arena in O(1).
pub struct BumpArena {
    base: NonNull<u8>,
    capacity: usize,
    offset: Cell<usize>,
    /// Start offset of the most recent allocation to enable in-place `grow` / `shrink`.
    last_alloc: Cell<usize>,
    backed_by_mmap: bool,
}

// Safety: BumpArena can be moved across threads (e.g. checked out from ArenaPool),
// though `&BumpArena` is intentionally `!Sync` because `offset` uses `Cell<usize>`.
unsafe impl Send for BumpArena {}

impl BumpArena {
    /// Allocate a new bump arena with at least `capacity` bytes, backed by anonymous `mmap`
    /// on Linux, with a heap fallback if the mapping fails.
    pub fn new(capacity: usize) -> Self {
        Self::with_page_advice(capacity, PageAdvice::Huge)
    }

    fn with_page_advice(capacity: usize, page_advice: PageAdvice) -> Self {
        let cap = capacity.max(SLAB_ALIGN).next_multiple_of(SLAB_ALIGN);
        // SAFETY: Anonymous private mmap with valid length.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                cap,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            // Fallback to aligned heap allocation if mmap fails.
            let layout = Layout::from_size_align(cap, 64).expect("valid arena layout");
            // SAFETY: `layout` has a non-zero size (`cap >= SLAB_ALIGN`) and a valid power-of-two
            // alignment; a null return is handled by the `NonNull::new` check below.
            let heap_ptr = unsafe { std::alloc::alloc(layout) };
            let base = NonNull::new(heap_ptr).expect("arena allocation OOM");
            return Self {
                base,
                capacity: cap,
                offset: Cell::new(0),
                last_alloc: Cell::new(usize::MAX),
                backed_by_mmap: false,
            };
        }
        // Request formatting can first touch a cold mapping while weights pin most RAM.
        // Base pages avoid direct compaction on the HTTP worker.
        #[cfg(target_os = "linux")]
        {
            let advice = match page_advice {
                PageAdvice::Huge => libc::MADV_HUGEPAGE,
                PageAdvice::Base => libc::MADV_NOHUGEPAGE,
            };
            // SAFETY: `ptr..ptr + cap` is the page-aligned anonymous mapping created above and is
            // owned by this arena; `madvise` only changes paging advice, not its contents.
            let _ = unsafe { libc::madvise(ptr, cap, advice) };
        }
        Self {
            base: NonNull::new(ptr.cast::<u8>()).expect("mmap returned null"),
            capacity: cap,
            offset: Cell::new(0),
            last_alloc: Cell::new(usize::MAX),
            backed_by_mmap: true,
        }
    }

    /// Wrap an externally owned aligned buffer (e.g. CUDA pinned UVA memory) without taking
    /// mmap ownership. Caller is responsible for freeing the backing memory after the arena drops.
    ///
    /// # Safety
    /// `base..base + capacity` must be valid, writable, and outlive the returned `BumpArena`.
    pub unsafe fn from_raw_parts(base: NonNull<u8>, capacity: usize) -> Self {
        Self {
            base,
            capacity,
            offset: Cell::new(0),
            last_alloc: Cell::new(usize::MAX),
            backed_by_mmap: false,
        }
    }

    /// Reclaim all memory in O(1).
    ///
    /// Takes `&mut self` so Rust's borrow checker guarantees no live `&BumpArena` allocations
    /// (`Vec<T, &BumpArena>`, `ArenaString<'_>`, slices) can exist across a reset!
    #[inline]
    pub fn reset(&mut self) {
        self.offset.set(0);
        self.last_alloc.set(usize::MAX);
    }

    /// Total size of the backing buffer in bytes.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Bytes handed out since the last reset, including alignment padding.
    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.offset.get()
    }

    /// Bytes still free at the tip of the arena (ignores alignment padding).
    #[inline]
    pub fn remaining_bytes(&self) -> usize {
        self.capacity.saturating_sub(self.offset.get())
    }

    /// Start address of the backing buffer.
    #[inline]
    pub fn base_ptr(&self) -> *mut u8 {
        self.base.as_ptr()
    }

    /// Create a `Vec<T, &BumpArena>` backed by this arena.
    #[inline]
    pub fn new_vec<T>(&self) -> Vec<T, &BumpArena> {
        Vec::new_in(self)
    }

    /// Create a `Vec<T, &BumpArena>` with pre-reserved capacity in this arena.
    #[inline]
    pub fn new_vec_with_capacity<T>(&self, cap: usize) -> Vec<T, &BumpArena> {
        Vec::with_capacity_in(cap, self)
    }

    /// Create a prompt builder that uses this arena while its contents fit.
    #[inline]
    pub fn new_string(&self, initial_cap: usize) -> ArenaString<'_> {
        ArenaString::with_capacity_in(initial_cap, self)
    }

    /// Allocate and copy a slice directly into the arena.
    ///
    /// # Errors
    /// Returns [`AllocError`] when the slice layout overflows or the arena has no room left.
    #[expect(
        clippy::mut_from_ref,
        reason = "each call returns a fresh, disjoint arena allocation; reset needs &mut self"
    )]
    pub fn alloc_slice_copy<T: Copy>(&self, src: &[T]) -> Result<&mut [T], AllocError> {
        let layout = Layout::array::<T>(src.len()).map_err(|_| AllocError)?;
        let raw = self.allocate(layout)?;
        let ptr = raw.as_ptr().cast::<T>();
        // SAFETY: `ptr` is a fresh arena allocation sized and aligned for `src.len()` values of
        // `T`, so it is valid for writes and cannot overlap the borrowed `src`.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), ptr, src.len()) };
        // SAFETY: the `src.len()` elements at `ptr` were initialized by the copy above, and the
        // allocation stays live and unaliased until `reset(&mut self)` or drop.
        Ok(unsafe { slice::from_raw_parts_mut(ptr, src.len()) })
    }

    /// Allocate a zero-initialized slice in the arena.
    ///
    /// The caller must only use `T` types for which the all-zero bit pattern is a valid value.
    ///
    /// # Errors
    /// Returns [`AllocError`] when the slice layout overflows or the arena has no room left.
    #[expect(
        clippy::mut_from_ref,
        reason = "each call returns a fresh, disjoint arena allocation; reset needs &mut self"
    )]
    pub fn alloc_slice_zeroed<T: Copy>(&self, len: usize) -> Result<&mut [T], AllocError> {
        let layout = Layout::array::<T>(len).map_err(|_| AllocError)?;
        let raw = self.allocate_zeroed(layout)?;
        let ptr = raw.as_ptr().cast::<T>();
        // SAFETY: `ptr` is a fresh, zero-filled arena allocation sized and aligned for `len`
        // values of `T`; it stays live and unaliased until `reset(&mut self)` or drop. The
        // zero bit pattern being a valid `T` is not enforced by the `Copy` bound (see above).
        Ok(unsafe { slice::from_raw_parts_mut(ptr, len) })
    }

    #[inline]
    fn alloc_raw(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let size = layout.size();
        let align = layout.align();
        if size == 0 {
            let ptr = NonNull::without_provenance(
                std::num::NonZeroUsize::new(align).expect("align is non-zero"),
            );
            return Ok(NonNull::slice_from_raw_parts(ptr, 0));
        }

        let base_addr = self.base.as_ptr().addr();
        let cur = self.offset.get();
        let aligned_addr = (base_addr.checked_add(cur).ok_or(AllocError)?)
            .checked_add(align - 1)
            .ok_or(AllocError)?
            & !(align - 1);
        let start = aligned_addr - base_addr;
        let end = start.checked_add(size).ok_or(AllocError)?;
        if end > self.capacity {
            return Err(AllocError);
        }
        self.offset.set(end);
        self.last_alloc.set(start);

        // SAFETY: `start + size <= self.capacity` was checked above, so `base + start` stays
        // inside the backing buffer and is non-null.
        let ptr = unsafe { self.base.add(start) };
        Ok(NonNull::slice_from_raw_parts(ptr, size))
    }
}

impl fmt::Debug for BumpArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BumpArena")
            .field("base", &self.base)
            .field("capacity", &self.capacity)
            .field("offset", &self.offset.get())
            .field("last_alloc", &self.last_alloc.get())
            .field("backed_by_mmap", &self.backed_by_mmap)
            .finish()
    }
}

impl Drop for BumpArena {
    fn drop(&mut self) {
        if self.backed_by_mmap {
            // SAFETY: `base..base + capacity` is the mapping created by `with_page_advice`, owned
            // solely by this arena; `&mut self` proves no allocation borrows it any more.
            let _ = unsafe { libc::munmap(self.base.as_ptr().cast(), self.capacity) };
        }
    }
}

// SAFETY: Every allocation returns a disjoint sub-slice of `self.base..self.base + self.capacity`
// properly aligned to `layout.align()`. Memory stays valid for the lifetime of `&BumpArena`
// (which cannot overlap with `reset(&mut self)` or `drop(&mut self)`).
unsafe impl Allocator for &BumpArena {
    #[inline]
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        self.alloc_raw(layout)
    }

    #[inline]
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        if layout.size() == 0 {
            return;
        }
        let rel = ptr.as_ptr().addr() - self.base.as_ptr().addr();
        // Reclaim if freeing the very last allocation at the tip of the bump pointer.
        if rel == self.last_alloc.get() && rel + layout.size() == self.offset.get() {
            self.offset.set(rel);
            self.last_alloc.set(usize::MAX);
        }
    }

    #[inline]
    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        debug_assert!(
            new_layout.size() >= old_layout.size(),
            "grow must not shrink the allocation"
        );
        if old_layout.size() == 0 {
            return self.alloc_raw(new_layout);
        }
        let rel = ptr.as_ptr().addr() - self.base.as_ptr().addr();
        // Fast path: extend in-place when growing the tip allocation with compatible alignment!
        if rel == self.last_alloc.get()
            && rel + old_layout.size() == self.offset.get()
            && ptr.as_ptr().addr().is_multiple_of(new_layout.align())
        {
            let new_end = rel.checked_add(new_layout.size()).ok_or(AllocError)?;
            if new_end <= self.capacity {
                self.offset.set(new_end);
                return Ok(NonNull::slice_from_raw_parts(ptr, new_layout.size()));
            }
            return Err(AllocError);
        }
        // Fallback: allocate new region and copy.
        let new_ptr = self.alloc_raw(new_layout)?;
        // SAFETY: the caller guarantees `ptr` holds `old_layout.size()` readable bytes; `new_ptr`
        // is a fresh, larger allocation past the current tip, so the ranges do not overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(
                ptr.as_ptr(),
                new_ptr.as_ptr().cast::<u8>(),
                old_layout.size(),
            );
        }
        Ok(new_ptr)
    }

    #[inline]
    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        debug_assert!(
            new_layout.size() <= old_layout.size(),
            "shrink must not grow the allocation"
        );
        if new_layout.size() == 0 {
            // SAFETY: the caller guarantees `ptr` is a live allocation of this arena described by
            // `old_layout`, which is exactly the `deallocate` contract.
            unsafe { self.deallocate(ptr, old_layout) };
            return self.alloc_raw(new_layout);
        }
        if ptr.as_ptr().addr().is_multiple_of(new_layout.align()) {
            let rel = ptr.as_ptr().addr() - self.base.as_ptr().addr();
            if rel == self.last_alloc.get() && rel + old_layout.size() == self.offset.get() {
                self.offset.set(rel + new_layout.size());
            }
            return Ok(NonNull::slice_from_raw_parts(ptr, new_layout.size()));
        }
        let new_ptr = self.alloc_raw(new_layout)?;
        // SAFETY: the caller guarantees `ptr` holds `old_layout.size() >= new_layout.size()`
        // readable bytes; `new_ptr` is a fresh allocation past the tip, so they do not overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(
                ptr.as_ptr(),
                new_ptr.as_ptr().cast::<u8>(),
                new_layout.size(),
            );
        }
        Ok(new_ptr)
    }
}

/// UTF-8 prompt builder. Small prompts use the reusable request arena and
/// larger prompts grow on the heap for the lifetime of the request.
pub struct ArenaString<'a> {
    storage: StringStorage<'a>,
}

enum StringStorage<'a> {
    Arena(Vec<u8, &'a BumpArena>),
    Heap(String),
}

impl<'a> ArenaString<'a> {
    /// Create an empty string with `cap` bytes reserved in `arena`, or on the heap when the
    /// arena has no room for `cap` bytes.
    pub fn with_capacity_in(cap: usize, arena: &'a BumpArena) -> Self {
        let mut bytes = Vec::new_in(arena);
        let storage = if bytes.try_reserve_exact(cap).is_ok() {
            StringStorage::Arena(bytes)
        } else {
            StringStorage::Heap(String::with_capacity(cap))
        };
        Self { storage }
    }

    /// Append `s`, moving the contents to the heap if the arena cannot grow any further.
    pub fn push_str(&mut self, s: &str) {
        match &mut self.storage {
            StringStorage::Heap(text) => text.push_str(s),
            StringStorage::Arena(bytes) => {
                // At the slab boundary the append may still fit without doubling capacity.
                if bytes.try_reserve(s.len()).is_ok() || bytes.try_reserve_exact(s.len()).is_ok() {
                    bytes.extend_from_slice(s.as_bytes());
                } else {
                    let mut text = String::with_capacity(bytes.len() + s.len());
                    text.push_str(self.as_str());
                    text.push_str(s);
                    self.storage = StringStorage::Heap(text);
                }
            }
        }
    }

    /// Append one character.
    #[inline]
    pub fn push(&mut self, c: char) {
        self.push_str(c.encode_utf8(&mut [0u8; 4]));
    }

    /// Borrow the contents as a `&str`.
    #[inline]
    pub fn as_str(&self) -> &str {
        match &self.storage {
            // SAFETY: All writes to the arena vector append complete UTF-8 strings.
            StringStorage::Arena(bytes) => unsafe { std::str::from_utf8_unchecked(bytes) },
            StringStorage::Heap(text) => text.as_str(),
        }
    }

    /// Length in bytes.
    #[inline]
    pub fn len(&self) -> usize {
        self.as_str().len()
    }

    /// Whether the string has no bytes.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.as_str().is_empty()
    }
}

impl fmt::Debug for ArenaString<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_str(), f)
    }
}

impl fmt::Write for ArenaString<'_> {
    #[inline]
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.push_str(s);
        Ok(())
    }

    #[inline]
    fn write_char(&mut self, c: char) -> fmt::Result {
        self.push(c);
        Ok(())
    }
}

impl Deref for ArenaString<'_> {
    type Target = str;
    #[inline]
    fn deref(&self) -> &str {
        self.as_str()
    }
}

/// Thread-safe pool of reusable [`BumpArena`]s for concurrent HTTP request handlers.
#[derive(Clone, Debug)]
pub struct ArenaPool {
    inner: Arc<Mutex<Vec<BumpArena>>>,
    arena_capacity: usize,
    max_pooled: usize,
}

impl ArenaPool {
    /// Create a pool of arenas of `arena_capacity` bytes each, with `prewarm` arenas mapped
    /// up front and at most `max_pooled` idle arenas kept after checkout returns.
    pub fn new(arena_capacity: usize, prewarm: usize, max_pooled: usize) -> Self {
        let mut arenas = Vec::with_capacity(prewarm);
        for _ in 0..prewarm {
            arenas.push(BumpArena::with_page_advice(arena_capacity, PageAdvice::Base));
        }
        Self {
            inner: Arc::new(Mutex::new(arenas)),
            arena_capacity,
            max_pooled,
        }
    }

    /// Take an idle arena from the pool, or map a new one when the pool is empty.
    pub fn checkout(&self) -> PooledArena {
        let arena = self
            .inner
            .lock()
            .pop()
            .unwrap_or_else(|| BumpArena::with_page_advice(self.arena_capacity, PageAdvice::Base));
        PooledArena {
            arena: Some(arena),
            pool: self.clone(),
        }
    }
}

/// RAII lease of a [`BumpArena`] that resets in O(1) and returns to the [`ArenaPool`] on drop.
#[derive(Debug)]
pub struct PooledArena {
    arena: Option<BumpArena>,
    pool: ArenaPool,
}

impl Deref for PooledArena {
    type Target = BumpArena;
    #[inline]
    fn deref(&self) -> &BumpArena {
        self.arena.as_ref().expect("arena present")
    }
}

impl DerefMut for PooledArena {
    #[inline]
    fn deref_mut(&mut self) -> &mut BumpArena {
        self.arena.as_mut().expect("arena present")
    }
}

impl Drop for PooledArena {
    fn drop(&mut self) {
        if let Some(mut arena) = self.arena.take() {
            arena.reset();
            let mut guard = self.pool.inner.lock();
            if guard.len() < self.pool.max_pooled {
                guard.push(arena);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write as _;

    #[test]
    fn bump_arena_vec_inplace_grow_and_reset() {
        let mut arena = BumpArena::new(1024 * 1024);
        {
            let mut v: Vec<u64, &BumpArena> = arena.new_vec_with_capacity(8);
            let initial_ptr = v.as_ptr();
            for i in 0..10_000u64 {
                v.push(i);
            }
            // Tip growth should stay in-place at initial_ptr!
            assert_eq!(v.as_ptr(), initial_ptr);
            assert_eq!(v[9999], 9999);
            assert!(arena.used_bytes() >= 10_000 * 8);
        }
        arena.reset();
        assert_eq!(arena.used_bytes(), 0);
    }

    #[test]
    fn arena_string_formatting() {
        let arena = BumpArena::new(256 * 1024);
        let mut s = arena.new_string(64);
        write!(s, "<｜User｜>hello {}", 42).unwrap();
        assert_eq!(s.as_str(), "<｜User｜>hello 42");
    }

    #[test]
    fn long_prompt_outgrows_the_arena_and_preserves_utf8() {
        let pool = ArenaPool::new(SLAB_ALIGN, 1, 1);
        let prefix = "界".repeat(SLAB_ALIGN / 3);
        let arena = pool.checkout();
        let mut prompt = arena.new_string(prefix.len());
        prompt.push_str(&prefix);
        prompt.push('🙂');
        write!(prompt, " answer {}", 47).unwrap();
        assert_eq!(prompt.as_str(), format!("{prefix}🙂 answer 47"));
        drop(prompt);
        drop(arena);

        let arena = pool.checkout();
        assert_eq!(arena.used_bytes(), 0);
        let mut oversized = arena.new_string(SLAB_ALIGN + 1);
        assert!(oversized.is_empty());
        oversized.push_str(&prefix);
        assert_eq!(oversized.len(), prefix.len());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn first_touch_of_each_request_arena_uses_base_pages() {
        let pool = ArenaPool::new(4 * 1024 * 1024, 1, 2);
        // Hold the prewarmed arena while checking out an overflow arena.
        let arenas = [pool.checkout(), pool.checkout()];
        let maps = std::fs::read_to_string("/proc/self/smaps").unwrap();
        for arena in arenas {
            let address = arena.base_ptr().addr();
            let mut lines = maps.lines();
            lines
                .find(|line| {
                    let Some((start, rest)) = line.split_once('-') else {
                        return false;
                    };
                    let end = rest.split_ascii_whitespace().next().unwrap_or("");
                    matches!(
                        (usize::from_str_radix(start, 16), usize::from_str_radix(end, 16)),
                        (Ok(start), Ok(end)) if (start..end).contains(&address)
                    )
                })
                .expect("request arena mapping");
            let flags = lines.find(|line| line.starts_with("VmFlags:")).unwrap();
            assert!(
                flags.split_ascii_whitespace().any(|flag| flag == "nh"),
                "{flags}"
            );
        }
    }

    #[test]
    fn arena_pool_reuses_and_resets() {
        let pool = ArenaPool::new(256 * 1024, 2, 4);
        let ptr1 = {
            let a = pool.checkout();
            let mut v = a.new_vec_with_capacity::<u32>(16);
            v.push(7);
            assert!(a.used_bytes() > 0);
            a.base_ptr()
        };
        let a2 = pool.checkout();
        assert_eq!(a2.base_ptr(), ptr1);
        assert_eq!(a2.used_bytes(), 0);
    }
}
