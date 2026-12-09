//! `NVMe` tier for prefix snapshots and window blocks.
//!
//! The rig has no swap. When free RAM falls below the prefix reserve, the prefix
//! cache writes snapshot parts to files on the repository's `NVMe` drive instead of
//! skipping or dropping them, the way Project Maya parks conversations past its RAM
//! cap. A restore reads back only the rows it needs. The files hold the same BF16
//! words, so a restore from disk is exact. They last one server run: opening the
//! tier empties the folder.

use std::fs::{self, File, OpenOptions};
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

use anyhow::{Context, Result, ensure};

use super::{PrefixSnapshot, PrefixWords, WindowBlock};

/// The spill folder, beside `models/` in the repository root.
const PREFIX_DISK_DIR: &str = "cache/prefix-snapshots";

/// `NVMe` bytes the spilled snapshots and window blocks may hold.
pub(super) const PREFIX_DISK_BYTES: usize = 128 * 1024 * 1024 * 1024;

/// One spill file. The last owner removes it.
struct DiskFile {
    path: PathBuf,
    file: File,
    bytes: usize,
    used: Arc<AtomicUsize>,
}

impl Drop for DiskFile {
    fn drop(&mut self) {
        self.used.fetch_sub(self.bytes, Ordering::Relaxed);
        if let Err(error) = fs::remove_file(&self.path) {
            tracing::warn!(path = %self.path.display(), %error, "Could not remove a prefix spill file");
        }
    }
}

/// `words` BF16 words at byte `offset` of a spill file.
#[derive(Clone)]
pub(super) struct DiskWords {
    file: Arc<DiskFile>,
    offset: u64,
    words: usize,
}

impl DiskWords {
    pub(super) const fn len(&self) -> usize {
        self.words
    }

    /// Read the first `dest.len()` words.
    pub(super) fn read_into(&self, dest: &mut [u16]) -> Result<()> {
        ensure!(
            dest.len() <= self.words,
            "read {} words from a {}-word prefix spill",
            dest.len(),
            self.words
        );
        let bytes = bytes_mut(dest);
        self.file
            .file
            .read_exact_at(bytes, self.offset)
            .with_context(|| format!("read prefix spill {}", self.file.path.display()))?;
        drop_cached(&self.file.file, self.offset, bytes.len());
        Ok(())
    }
}

/// Host words kept in RAM or spilled to `NVMe`.
pub(super) enum HostWords {
    Ram(Vec<u16>),
    Disk(DiskWords),
}

impl HostWords {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Ram(words) => words.len(),
            Self::Disk(words) => words.len(),
        }
    }

    pub(super) fn ram_bytes(&self) -> usize {
        match self {
            Self::Ram(words) => size_of_val(words.as_slice()),
            Self::Disk(_) => 0,
        }
    }

    pub(super) fn as_ram(&self) -> Option<&[u16]> {
        match self {
            Self::Ram(words) => Some(words),
            Self::Disk(_) => None,
        }
    }

    /// Copy the first `dest.len()` words into `dest`.
    pub(super) fn read_into(&self, dest: &mut [u16]) -> Result<()> {
        match self {
            Self::Ram(words) => {
                ensure!(dest.len() <= words.len(), "read past saved prefix words");
                dest.copy_from_slice(&words[..dest.len()]);
                Ok(())
            }
            Self::Disk(words) => words.read_into(dest),
        }
    }
}

/// The spill folder and the files in it.
pub(super) struct PrefixDisk {
    dir: PathBuf,
    used: Arc<AtomicUsize>,
    next_id: u64,
    /// RAM window blocks already spilled, so snapshots that share one share its file.
    /// The `Weak` to the RAM block keeps its allocation, so its address cannot be reused.
    spilled_blocks: Vec<(Weak<WindowBlock>, Weak<WindowBlock>)>,
    /// Tests set this to send every snapshot and window block to disk.
    pub(super) force: bool,
}

impl PrefixDisk {
    /// Open the folder beside the checkpoint link's `models/` directory and remove the
    /// previous run's files.
    ///
    /// # Errors
    ///
    /// Returns an error when the folder cannot be created or emptied.
    pub(super) fn open(model_dir: &Path) -> Result<Self> {
        let root = model_dir.parent().and_then(Path::parent).unwrap_or(Path::new(""));
        Self::open_in(&root.join(PREFIX_DISK_DIR))
    }

    #[cfg(test)]
    pub(super) fn open_in_for_tests(dir: &Path) -> Result<Self> {
        Self::open_in(dir)
    }

    fn open_in(dir: &Path) -> Result<Self> {
        fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        for entry in fs::read_dir(dir).with_context(|| format!("list {}", dir.display()))? {
            let path = entry?.path();
            if path.extension().is_some_and(|ext| ext == "bin") {
                fs::remove_file(&path).with_context(|| format!("remove {}", path.display()))?;
            }
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            used: Arc::default(),
            next_id: 0,
            spilled_blocks: Vec::new(),
            force: false,
        })
    }

    pub(super) fn used_bytes(&self) -> usize {
        self.used.load(Ordering::Relaxed)
    }

    /// Write `parts` into one new file and return each part's place in order.
    ///
    /// # Errors
    ///
    /// Returns an error when the file cannot be written; a partial file is removed.
    pub(super) fn write(&mut self, parts: &[&[u16]]) -> Result<Vec<DiskWords>> {
        let path = self.dir.join(format!("{:016x}.bin", self.next_id));
        self.next_id += 1;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .with_context(|| format!("create {}", path.display()))?;
        let mut owner = DiskFile {
            path,
            file,
            bytes: 0,
            used: Arc::clone(&self.used),
        };
        let mut offsets = Vec::with_capacity(parts.len());
        let mut end = 0;
        for part in parts {
            let bytes = as_bytes(part);
            owner
                .file
                .write_all_at(bytes, end)
                .with_context(|| format!("write {}", owner.path.display()))?;
            offsets.push(end);
            end += u64::try_from(bytes.len())?;
        }
        owner
            .file
            .sync_data()
            .with_context(|| format!("sync {}", owner.path.display()))?;
        let bytes = usize::try_from(end)?;
        drop_cached(&owner.file, 0, bytes);
        owner.bytes = bytes;
        self.used.fetch_add(bytes, Ordering::Relaxed);
        let file = Arc::new(owner);
        Ok(parts
            .iter()
            .zip(offsets)
            .map(|(part, offset)| DiskWords {
                file: Arc::clone(&file),
                offset,
                words: part.len(),
            })
            .collect())
    }

    /// Spilled copies of `words`, in order. RAM entries are written into one new file;
    /// spilled entries are shared.
    fn spill_words(&mut self, words: &[&HostWords]) -> Result<Vec<HostWords>> {
        let ram: Vec<&[u16]> = words.iter().filter_map(|w| w.as_ram()).collect();
        let mut written = if ram.is_empty() {
            Vec::new()
        } else {
            self.write(&ram)?
        }
        .into_iter();
        words
            .iter()
            .map(|w| match w {
                HostWords::Ram(_) => written
                    .next()
                    .map(HostWords::Disk)
                    .context("missing spilled prefix words"),
                HostWords::Disk(disk) => Ok(HostWords::Disk(disk.clone())),
            })
            .collect()
    }

    /// The spilled form of `block`. Each RAM block is written once; later calls share it.
    ///
    /// # Errors
    ///
    /// Returns an error when the block cannot be written.
    pub(super) fn spill_block(&mut self, block: &Arc<WindowBlock>) -> Result<Arc<WindowBlock>> {
        if block.approx_bytes == 0 {
            return Ok(Arc::clone(block));
        }
        self.spilled_blocks
            .retain(|(ram, disk)| ram.strong_count() > 0 && disk.strong_count() > 0);
        if let Some(disk) = self
            .spilled_blocks
            .iter()
            .find(|(ram, _)| std::ptr::eq(ram.as_ptr(), Arc::as_ptr(block)))
            .and_then(|(_, disk)| disk.upgrade())
        {
            return Ok(disk);
        }
        let parts: Vec<&HostWords> = std::iter::once(&block.window_kv)
            .chain(block.mtp_window_kv.as_ref())
            .collect();
        let mut spilled = self.spill_words(&parts)?.into_iter();
        let window_kv = spilled.next().context("missing spilled window")?;
        let disk = Arc::new(WindowBlock {
            window_kv,
            mtp_window_kv: spilled.next(),
            approx_bytes: 0,
        });
        self.spilled_blocks
            .push((Arc::downgrade(block), Arc::downgrade(&disk)));
        Ok(disk)
    }

    /// A new window block written straight from pinned staging.
    ///
    /// # Errors
    ///
    /// Returns an error when the block cannot be written.
    pub(super) fn window_block(&mut self, window_kv: &[u16], mtp: Option<&[u16]>) -> Result<WindowBlock> {
        let parts: Vec<&[u16]> = std::iter::once(window_kv).chain(mtp).collect();
        let mut written = self.write(&parts)?.into_iter().map(HostWords::Disk);
        Ok(WindowBlock {
            window_kv: written.next().context("missing written window")?,
            mtp_window_kv: written.next(),
            approx_bytes: 0,
        })
    }

    /// Move every RAM part of `snap` to disk. Each part is replaced only after its
    /// write succeeds, so a failed spill leaves a usable snapshot.
    ///
    /// # Errors
    ///
    /// Returns the first write error.
    pub(super) fn spill_snapshot(&mut self, snap: &mut PrefixSnapshot) -> Result<()> {
        let moved = self.spill_snapshot_parts(snap);
        snap.approx_bytes = snap.ram_bytes();
        moved
    }

    fn spill_snapshot_parts(&mut self, snap: &mut PrefixSnapshot) -> Result<()> {
        let rings: Vec<&HostWords> = std::iter::once(&snap.window_kv)
            .chain(snap.mtp_window_kv.as_ref())
            .collect();
        if rings.iter().any(|ring| ring.ram_bytes() > 0) {
            let mut spilled = self.spill_words(&rings)?.into_iter();
            snap.window_kv = spilled.next().context("missing spilled ring")?;
            if snap.mtp_window_kv.is_some() {
                snap.mtp_window_kv = spilled.next();
            }
        }
        for words in snap.compress_kv.iter_mut().chain(&mut snap.index_k) {
            words.spill(self)?;
        }
        for block in &mut snap.window_blocks {
            *block = self.spill_block(block)?;
        }
        Ok(())
    }
}

impl PrefixSnapshot {
    /// Host RAM this snapshot owns, counting shared chunks and blocks in full.
    pub(super) fn ram_bytes(&self) -> usize {
        let states: usize = self
            .comp_kv_state
            .iter()
            .chain(&self.comp_sc_state)
            .map(|state| size_of_val(state.as_slice()))
            .sum();
        let words: usize = self
            .compress_kv
            .iter()
            .chain(&self.index_k)
            .map(PrefixWords::ram_bytes)
            .sum();
        let blocks: usize = self.window_blocks.iter().map(|block| block.approx_bytes).sum();
        self.window_kv.ram_bytes()
            + self.mtp_window_kv.as_ref().map_or(0, HostWords::ram_bytes)
            + self.logits.as_ref().map_or(0, |row| size_of_val(row.as_slice()))
            + states
            + words
            + blocks
    }

    /// Whether any part of this snapshot lives in a spill file.
    pub(super) fn on_disk(&self) -> bool {
        matches!(self.window_kv, HostWords::Disk(_))
            || self.compress_kv.iter().chain(&self.index_k).any(PrefixWords::on_disk)
            || self.window_blocks.iter().any(|block| matches!(block.window_kv, HostWords::Disk(_)))
    }
}

fn as_bytes(words: &[u16]) -> &[u8] {
    // SAFETY: `u16` has no padding and `u8` has alignment 1, so the byte view covers
    // exactly the same initialized memory for the same lifetime.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), size_of_val(words)) }
}

fn bytes_mut(words: &mut [u16]) -> &mut [u8] {
    // SAFETY: As in `as_bytes`. Every byte pattern is a valid `u16`, and the exclusive
    // borrow moves to the byte view for its lifetime.
    unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast(), size_of_val(words)) }
}

/// Drop a range from the page cache, so spill traffic does not push out the Engram
/// tables' pages. Advice only; failure changes nothing.
fn drop_cached(file: &File, offset: u64, len: usize) {
    let (Ok(offset), Ok(len)) = (libc::off_t::try_from(offset), libc::off_t::try_from(len)) else {
        return;
    };
    // SAFETY: `posix_fadvise` reads only its integer arguments, and `file` keeps the
    // descriptor open for the call.
    let _ = unsafe { libc::posix_fadvise(file.as_raw_fd(), offset, len, libc::POSIX_FADV_DONTNEED) };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("ds-prefix-disk-{name}-{}", std::process::id()))
    }

    fn words(seed: u16, len: usize) -> Vec<u16> {
        (0..len).map(|i| seed.wrapping_mul(31).wrapping_add(u16::try_from(i % 65_521).unwrap_or(0))).collect()
    }

    #[test]
    fn spilled_words_read_back_exactly_and_the_last_owner_removes_the_file() -> Result<()> {
        let dir = folder("round-trip");
        let mut disk = PrefixDisk::open_in(&dir)?;
        let (a, b) = (words(1, 1000), words(2, 3));
        let mut written = disk.write(&[&a, &b])?;
        ensure!(disk.used_bytes() == 2 * (a.len() + b.len()));
        let second = written.pop().context("second part")?;
        let first = written.pop().context("first part")?;
        let mut whole = vec![0; a.len()];
        first.read_into(&mut whole)?;
        ensure!(whole == a);
        let mut start = vec![0; 2];
        second.read_into(&mut start)?;
        ensure!(start == b[..2]);
        ensure!(second.read_into(&mut [0; 4]).is_err());
        let path = first.file.path.clone();
        drop(first);
        ensure!(path.exists());
        drop(second);
        ensure!(!path.exists());
        ensure!(disk.used_bytes() == 0);
        fs::remove_dir(&dir)?;
        Ok(())
    }

    #[test]
    fn opening_the_tier_removes_the_previous_runs_files() -> Result<()> {
        let dir = folder("stale");
        fs::create_dir_all(&dir)?;
        fs::write(dir.join("0000000000000007.bin"), [1, 2])?;
        let disk = PrefixDisk::open_in(&dir)?;
        ensure!(fs::read_dir(&dir)?.count() == 0);
        drop(disk);
        fs::remove_dir(&dir)?;
        Ok(())
    }

    #[test]
    fn a_shared_ram_block_spills_to_one_file() -> Result<()> {
        let dir = folder("blocks");
        let mut disk = PrefixDisk::open_in(&dir)?;
        let window = words(3, 64);
        let block = Arc::new(WindowBlock {
            window_kv: HostWords::Ram(window.clone()),
            mtp_window_kv: Some(HostWords::Ram(words(4, 8))),
            approx_bytes: 2 * 72,
        });
        let first = disk.spill_block(&block)?;
        let second = disk.spill_block(&block)?;
        ensure!(Arc::ptr_eq(&first, &second));
        ensure!(first.approx_bytes == 0);
        ensure!(disk.used_bytes() == 2 * 72);
        let mut read = vec![0; window.len()];
        first.window_kv.read_into(&mut read)?;
        ensure!(read == window);
        ensure!(Arc::ptr_eq(&disk.spill_block(&first)?, &first));
        drop((first, second));
        ensure!(disk.used_bytes() == 0);
        let third = disk.spill_block(&block)?;
        ensure!(disk.used_bytes() == 2 * 72);
        drop(third);
        drop(disk);
        fs::remove_dir(&dir)?;
        Ok(())
    }
}
