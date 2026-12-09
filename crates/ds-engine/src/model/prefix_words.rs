//! Immutable host copies of populated native BF16 KV rows and index keys.
use std::sync::Arc;

const WORDS_PER_CHUNK: usize = 256 * 1024;

pub(super) enum PrefixWords {
    Small(Box<[u16]>),
    Chunks(Vec<Arc<[u16]>>),
}

impl PrefixWords {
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
                if let Some(chunk) = previous.get(index)
                    && chunk.as_ref() == source
                {
                    *reused_bytes += size_of_val(source);
                    return Arc::clone(chunk);
                }
                Arc::from(source)
            })
            .collect();
        Self::Chunks(chunks)
    }

    pub(super) fn restore(&self, dest: &mut [u16]) {
        match self {
            Self::Small(words) => dest.copy_from_slice(&words[..dest.len()]),
            Self::Chunks(chunks) => {
                for (index, part) in dest.chunks_mut(WORDS_PER_CHUNK).enumerate() {
                    part.copy_from_slice(&chunks[index][..part.len()]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{PrefixWords, WORDS_PER_CHUNK};

    #[test]
    fn only_equal_chunks_survive_branch_extension_and_parent_eviction() {
        let n = WORDS_PER_CHUNK;
        let original: Vec<_> = (0..3 * n + 5).map(|i| u16::try_from(i % 65521).expect("65521 fits in u16")).collect();
        let mut shared = 0;
        let parent = PrefixWords::save(&original, None, &mut shared);
        let mut branch = original.clone();
        branch[n] ^= 0x8000;
        branch.extend([0x7fc1, 0xffff]);
        let child = PrefixWords::save(&branch, Some(&parent), &mut shared);
        assert_eq!(shared, 2 * n * size_of::<u16>());
        let mut restored = vec![0; original.len()];
        parent.restore(&mut restored);
        assert_eq!(restored, original);
        drop(parent);
        for end in [0, 1, n - 1, n, n + 1, branch.len() - 1, branch.len()] {
            let mut restored = vec![0; end];
            child.restore(&mut restored);
            assert_eq!(restored, branch[..end]);
        }
        let small = PrefixWords::save(&branch[..n], Some(&child), &mut shared);
        let mut short = vec![0; 19];
        small.restore(&mut short);
        assert_eq!(short, branch[..19]);
    }
}
