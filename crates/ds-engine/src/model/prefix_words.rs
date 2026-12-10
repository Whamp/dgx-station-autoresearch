//! Immutable host copies of populated native KV rows and index keys, in the storage format.
use std::sync::Arc;

use anyhow::{Context, Result};

use super::prefix_disk::{DiskWords, PrefixDisk};

const WORDS_PER_CHUNK: usize = 256 * 1024;

/// One chunk of saved words, in RAM or in a spill file.
pub(super) enum Chunk {
    Ram(Arc<[u16]>),
    Disk(DiskWords),
}

impl Chunk {
    fn len(&self) -> usize {
        match self {
            Self::Ram(words) => words.len(),
            Self::Disk(words) => words.len(),
        }
    }

    fn read_into(&self, dest: &mut [u16]) -> Result<()> {
        match self {
            Self::Ram(words) => {
                dest.copy_from_slice(&words[..dest.len()]);
                Ok(())
            }
            Self::Disk(words) => words.read_into(dest),
        }
    }

    /// A copy that costs no new RAM: the same `Arc` or the same file range.
    fn share(&self) -> Self {
        match self {
            Self::Ram(words) => Self::Ram(Arc::clone(words)),
            Self::Disk(words) => Self::Disk(words.clone()),
        }
    }
}

pub(super) enum PrefixWords {
    Small(Box<[u16]>),
    Chunks(Vec<Chunk>),
}

impl PrefixWords {
    /// Save `words` in RAM, sharing equal RAM chunks of `previous`.
    pub(super) fn save(words: &[u16], previous: Option<&Self>, reused_bytes: &mut usize) -> Self {
        if words.len() <= WORDS_PER_CHUNK {
            return Self::Small(words.into());
        }
        let previous = match previous {
            Some(Self::Chunks(chunks)) => chunks.as_slice(),
            _ => &[],
        };
        let chunks = words
            .chunks(WORDS_PER_CHUNK)
            .enumerate()
            .map(|(index, source)| {
                if let Some(Chunk::Ram(chunk)) = previous.get(index)
                    && chunk.as_ref() == source
                {
                    *reused_bytes += size_of_val(source);
                    return Chunk::Ram(Arc::clone(chunk));
                }
                Chunk::Ram(Arc::from(source))
            })
            .collect();
        Self::Chunks(chunks)
    }

    /// Save `words` without new RAM beyond a small remainder: share equal chunks of
    /// `previous` (RAM or disk) and write the rest into one spill file.
    ///
    /// # Errors
    ///
    /// Returns an error when a spilled chunk cannot be read or the new file cannot be written.
    pub(super) fn save_to_disk(
        words: &[u16],
        previous: Option<&Self>,
        disk: &mut PrefixDisk,
        reused_bytes: &mut usize,
    ) -> Result<Self> {
        if words.len() <= WORDS_PER_CHUNK {
            return Ok(Self::Small(words.into()));
        }
        let previous = match previous {
            Some(Self::Chunks(chunks)) => chunks.as_slice(),
            _ => &[],
        };
        let mut probe = Vec::new();
        let mut kept = Vec::new();
        let mut fresh = Vec::new();
        for (index, source) in words.chunks(WORDS_PER_CHUNK).enumerate() {
            let shared = match previous.get(index) {
                Some(chunk) if chunk.len() == source.len() => {
                    probe.resize(source.len(), 0);
                    chunk.read_into(&mut probe)?;
                    (probe == source).then(|| chunk.share())
                }
                _ => None,
            };
            if shared.is_some() {
                *reused_bytes += size_of_val(source);
            } else {
                fresh.push(source);
            }
            kept.push(shared);
        }
        let written = if fresh.is_empty() {
            Vec::new()
        } else {
            disk.write(&fresh)?
        };
        let mut written = written.into_iter().map(Chunk::Disk);
        let chunks = kept
            .into_iter()
            .map(|chunk| chunk.or_else(|| written.next()))
            .collect::<Option<Vec<_>>>()
            .context("missing written prefix chunk")?;
        Ok(Self::Chunks(chunks))
    }

    /// Copy the first `dest.len()` saved words into `dest`.
    ///
    /// # Errors
    ///
    /// Returns an error when a spilled chunk cannot be read.
    pub(super) fn restore(&self, dest: &mut [u16]) -> Result<()> {
        match self {
            Self::Small(words) => dest.copy_from_slice(&words[..dest.len()]),
            Self::Chunks(chunks) => {
                for (index, part) in dest.chunks_mut(WORDS_PER_CHUNK).enumerate() {
                    chunks[index].read_into(part)?;
                }
            }
        }
        Ok(())
    }

    /// RAM held by these words, counting shared chunks in full.
    pub(super) fn ram_bytes(&self) -> usize {
        match self {
            Self::Small(words) => size_of_val(words.as_ref()),
            Self::Chunks(chunks) => chunks
                .iter()
                .map(|chunk| match chunk {
                    Chunk::Ram(words) => size_of_val(words.as_ref()),
                    Chunk::Disk(_) => 0,
                })
                .sum(),
        }
    }

    pub(super) fn on_disk(&self) -> bool {
        matches!(self, Self::Chunks(chunks) if chunks.iter().any(|c| matches!(c, Chunk::Disk(_))))
    }

    /// Move the RAM chunks into one spill file. Small words stay in RAM.
    ///
    /// # Errors
    ///
    /// Returns an error when the file cannot be written; the words are then unchanged.
    pub(super) fn spill(&mut self, disk: &mut PrefixDisk) -> Result<()> {
        let Self::Chunks(chunks) = self else {
            return Ok(());
        };
        let ram: Vec<&[u16]> = chunks
            .iter()
            .filter_map(|chunk| match chunk {
                Chunk::Ram(words) => Some(words.as_ref()),
                Chunk::Disk(_) => None,
            })
            .collect();
        if ram.is_empty() {
            return Ok(());
        }
        let mut written = disk.write(&ram)?.into_iter();
        for chunk in chunks.iter_mut() {
            if matches!(chunk, Chunk::Ram(_))
                && let Some(words) = written.next()
            {
                *chunk = Chunk::Disk(words);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{PrefixDisk, PrefixWords, WORDS_PER_CHUNK};
    use anyhow::ensure;

    #[test]
    fn only_equal_chunks_survive_branch_extension_and_parent_eviction() -> anyhow::Result<()> {
        let n = WORDS_PER_CHUNK;
        let original: Vec<_> = (0..3 * n + 5).map(|i| u16::try_from(i % 65521).expect("65521 fits in u16")).collect();
        let mut shared = 0;
        let parent = PrefixWords::save(&original, None, &mut shared);
        let mut branch = original.clone();
        branch[n] ^= 0x8000;
        branch.extend([0x7fc1, 0xffff]);
        let child = PrefixWords::save(&branch, Some(&parent), &mut shared);
        ensure!(shared == 2 * n * size_of::<u16>());
        let mut restored = vec![0; original.len()];
        parent.restore(&mut restored)?;
        ensure!(restored == original);
        drop(parent);
        for end in [0, 1, n - 1, n, n + 1, branch.len() - 1, branch.len()] {
            let mut restored = vec![0; end];
            child.restore(&mut restored)?;
            ensure!(restored == branch[..end]);
        }
        let small = PrefixWords::save(&branch[..n], Some(&child), &mut shared);
        let mut short = vec![0; 19];
        small.restore(&mut short)?;
        ensure!(short == branch[..19]);
        Ok(())
    }

    #[test]
    fn disk_saves_share_equal_chunks_and_restore_every_prefix_exactly() -> anyhow::Result<()> {
        let n = WORDS_PER_CHUNK;
        let dir = super::super::prefix_disk::tests::folder("words");
        let mut disk = PrefixDisk::open_in_for_tests(&dir)?;
        let original: Vec<_> = (0..3 * n + 5).map(|i| u16::try_from(i % 65519).expect("fits in u16")).collect();
        let mut shared = 0;
        let mut parent = PrefixWords::save(&original, None, &mut shared);
        parent.spill(&mut disk)?;
        ensure!(parent.ram_bytes() == 0);
        ensure!(parent.on_disk());
        let mut branch = original.clone();
        branch[2 * n + 1] ^= 1;
        let before = disk.used_bytes();
        let child = PrefixWords::save_to_disk(&branch, Some(&parent), &mut disk, &mut shared)?;
        ensure!(shared == (2 * n + 5) * size_of::<u16>());
        ensure!(disk.used_bytes() - before == n * size_of::<u16>());
        for (words, source) in [(&parent, &original), (&child, &branch)] {
            for end in [0, 1, n, 2 * n + 2, source.len()] {
                let mut restored = vec![0; end];
                words.restore(&mut restored)?;
                ensure!(restored == source[..end]);
            }
        }
        drop((parent, child));
        ensure!(disk.used_bytes() == 0);
        drop(disk);
        std::fs::remove_dir(&dir)?;
        Ok(())
    }
}
