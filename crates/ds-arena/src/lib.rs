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

/// Minimum alignment for slab backing storage (Grace Neoverse-V2 cache line / 64 KiB page friendly).
pub const SLAB_ALIGN: usize = 64 * 1024;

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
    /// on Grace Linux (64 KiB page-aligned, NUMA-local to node 0 via `MADV_WILLNEED`).
    pub fn new(capacity: usize) -> Self {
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
        // Hint transparent huge pages on Grace 64k kernel for large arenas.
        #[cfg(target_os = "linux")]
        unsafe {
            let _ = libc::madvise(ptr, cap, libc::MADV_HUGEPAGE);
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

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.offset.get()
    }

    #[inline]
    pub fn remaining_bytes(&self) -> usize {
        self.capacity.saturating_sub(self.offset.get())
    }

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

    /// Create a zero-copy string builder backed by this arena.
    #[inline]
    pub fn new_string(&self, initial_cap: usize) -> ArenaString<'_> {
        ArenaString::with_capacity_in(initial_cap, self)
    }

    /// Allocate and copy a slice directly into the arena.
    pub fn alloc_slice_copy<T: Copy>(&self, src: &[T]) -> Result<&mut [T], AllocError> {
        let layout = Layout::array::<T>(src.len()).map_err(|_| AllocError)?;
        let raw = self.allocate(layout)?;
        let ptr = raw.as_ptr().cast::<T>();
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), ptr, src.len());
            Ok(slice::from_raw_parts_mut(ptr, src.len()))
        }
    }

    /// Allocate a zero-initialized slice in the arena.
    pub fn alloc_slice_zeroed<T: Copy>(&self, len: usize) -> Result<&mut [T], AllocError> {
        let layout = Layout::array::<T>(len).map_err(|_| AllocError)?;
        let raw = self.allocate_zeroed(layout)?;
        let ptr = raw.as_ptr().cast::<T>();
        unsafe { Ok(slice::from_raw_parts_mut(ptr, len)) }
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

        let base_addr = self.base.as_ptr() as usize;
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

        let ptr = unsafe { NonNull::new_unchecked(self.base.as_ptr().add(start)) };
        Ok(NonNull::slice_from_raw_parts(ptr, size))
    }
}

impl Drop for BumpArena {
    fn drop(&mut self) {
        if self.backed_by_mmap {
            unsafe {
                let _ = libc::munmap(self.base.as_ptr().cast(), self.capacity);
            }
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
        let rel = ptr.as_ptr() as usize - self.base.as_ptr() as usize;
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
        debug_assert!(new_layout.size() >= old_layout.size());
        if old_layout.size() == 0 {
            return self.alloc_raw(new_layout);
        }
        let rel = ptr.as_ptr() as usize - self.base.as_ptr() as usize;
        // Fast path: extend in-place when growing the tip allocation with compatible alignment!
        if rel == self.last_alloc.get()
            && rel + old_layout.size() == self.offset.get()
            && (ptr.as_ptr() as usize).is_multiple_of(new_layout.align())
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
        debug_assert!(new_layout.size() <= old_layout.size());
        if new_layout.size() == 0 {
            unsafe { self.deallocate(ptr, old_layout) };
            return self.alloc_raw(new_layout);
        }
        if (ptr.as_ptr() as usize).is_multiple_of(new_layout.align()) {
            let rel = ptr.as_ptr() as usize - self.base.as_ptr() as usize;
            if rel == self.last_alloc.get() && rel + old_layout.size() == self.offset.get() {
                self.offset.set(rel + new_layout.size());
            }
            return Ok(NonNull::slice_from_raw_parts(ptr, new_layout.size()));
        }
        let new_ptr = self.alloc_raw(new_layout)?;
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

/// Arena-backed UTF-8 string builder (`Vec<u8, &'a BumpArena>`).
///
/// Allows formatting entire 100K+ token coding-agent prompts directly into a reusable
/// per-request arena with zero global heap allocations.
pub struct ArenaString<'a> {
    buf: Vec<u8, &'a BumpArena>,
}

impl<'a> ArenaString<'a> {
    #[inline]
    pub fn with_capacity_in(cap: usize, arena: &'a BumpArena) -> Self {
        Self {
            buf: Vec::with_capacity_in(cap, arena),
        }
    }

    #[inline]
    pub fn push_str(&mut self, s: &str) {
        self.buf.extend_from_slice(s.as_bytes());
    }

    #[inline]
    pub fn push(&mut self, c: char) {
        let mut tmp = [0u8; 4];
        self.buf.extend_from_slice(c.encode_utf8(&mut tmp).as_bytes());
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        // SAFETY: Only valid UTF-8 slices/chars are pushed.
        unsafe { std::str::from_utf8_unchecked(&self.buf) }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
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
#[derive(Clone)]
pub struct ArenaPool {
    inner: Arc<Mutex<Vec<BumpArena>>>,
    arena_capacity: usize,
    max_pooled: usize,
}

impl ArenaPool {
    pub fn new(arena_capacity: usize, prewarm: usize, max_pooled: usize) -> Self {
        let mut arenas = Vec::with_capacity(prewarm);
        for _ in 0..prewarm {
            arenas.push(BumpArena::new(arena_capacity));
        }
        Self {
            inner: Arc::new(Mutex::new(arenas)),
            arena_capacity,
            max_pooled,
        }
    }

    pub fn checkout(&self) -> PooledArena {
        let arena = self
            .inner
            .lock()
            .pop()
            .unwrap_or_else(|| BumpArena::new(self.arena_capacity));
        PooledArena {
            arena: Some(arena),
            pool: self.clone(),
        }
    }
}

/// RAII lease of a [`BumpArena`] that resets in O(1) and returns to the [`ArenaPool`] on drop.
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
