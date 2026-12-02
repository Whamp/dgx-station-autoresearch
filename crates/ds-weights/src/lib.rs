//! Zero-copy GGUF and Project Maya pack loading, with a server60 weight residency plan.

mod dfly2;

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::ErrorKind;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ds_config::{ds41, hw};
use memmap2::{Advice, Mmap, UncheckedAdvice};
use rayon::prelude::*;

unsafe extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}

const POSIX_FADV_WILLNEED: i32 = 3;
const POSIX_FADV_DONTNEED: i32 = 4;
const ENGRAM_CACHE_RESERVE: u64 = 48 * 1024 * 1024 * 1024;
const GGUF_ALIGNMENT: usize = 32;
const MAYA_PACK_DIR: &str = "maya-ds4";

macro_rules! tensor_dtypes {
    ($($name:ident $(= $id:literal)? : $elems:literal, $bytes:literal;)*) => {
        /// The on-disk data type of a GGML tensor or Project Maya pack entry.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[non_exhaustive]
        #[expect(non_camel_case_types, missing_docs, reason = "canonical GGML type spellings")]
        pub enum DType {
            $($name,)*
        }

        impl DType {
            /// Resolve a GGML type ID. Pack-only scalar formats have no GGML ID.
            ///
            /// # Errors
            /// Returns an error for unsupported or unassigned IDs.
            pub fn from_ggml_id(id: u32) -> Result<Self> {
                match id {
                    $($($id => Ok(Self::$name),)?)*
                    _ => bail!("unsupported GGML dtype id {id}"),
                }
            }

            /// Resolve a dtype in a Project Maya tensor manifest.
            ///
            /// # Errors
            /// Returns an error for an unsupported dtype.
            pub fn from_maya_name(name: &str) -> Result<Self> {
                match name {
                    "F8_E4M3" => Ok(Self::F8E4M3),
                    "F8_E8M0" => Ok(Self::F8E8M0),
                    $(stringify!($name) => Ok(Self::$name),)*
                    _ => bail!("unsupported Project Maya dtype {name}"),
                }
            }

            /// Number of logical elements per storage block.
            pub const fn block_elems(self) -> usize {
                match self { $(Self::$name => $elems,)* }
            }

            /// Number of encoded bytes per storage block, including its scales.
            pub const fn block_bytes(self) -> usize {
                match self { $(Self::$name => $bytes,)* }
            }

            /// Encoded byte length of a tensor containing complete blocks.
            ///
            /// # Errors
            /// Returns an error for partial blocks or a byte length that overflows.
            pub fn tensor_byte_len(self, nelems: usize) -> Result<usize> {
                ensure!(
                    nelems.is_multiple_of(self.block_elems()),
                    "{self:?} tensor has a partial block ({nelems} elements)"
                );
                (nelems / self.block_elems())
                    .checked_mul(self.block_bytes())
                    .context("tensor byte length overflow")
            }
        }
    };
}

tensor_dtypes! {
    F32 = 0: 1, 4;
    F16 = 1: 1, 2;
    BF16 = 30: 1, 2;
    Q4_0 = 2: 32, 18;
    Q4_1 = 3: 32, 20;
    Q5_0 = 6: 32, 22;
    Q5_1 = 7: 32, 24;
    Q8_0 = 8: 32, 34;
    Q8_1 = 9: 32, 36;
    Q2_K = 10: 256, 84;
    Q3_K = 11: 256, 110;
    Q4_K = 12: 256, 144;
    Q5_K = 13: 256, 176;
    Q6_K = 14: 256, 210;
    Q8_K = 15: 256, 292;
    IQ2_XXS = 16: 256, 66;
    IQ2_XS = 17: 256, 74;
    IQ3_XXS = 18: 256, 98;
    IQ1_S = 19: 256, 50;
    IQ4_NL = 20: 32, 18;
    IQ3_S = 21: 256, 110;
    IQ2_S = 22: 256, 82;
    IQ4_XS = 23: 256, 136;
    IQ1_M = 29: 256, 56;
    MXFP4 = 39: 32, 17;
    // GGML stores four 16-element sub-blocks together, with four scale bytes.
    NVFP4 = 40: 16, 9;
    F8E4M3 = 43: 1, 1;
    F8E8M0: 1, 1;
    I8 = 24: 1, 1;
    U8: 1, 1;
    I32 = 26: 1, 4;
    I64 = 27: 1, 8;
}

/// Planned placement of raw tensor bytes. Opening the store only maps files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MemoryTier {
    /// Resident on the specified RTX 3090 ordinal.
    GpuVram(u8),
    /// Pinned DDR4 host memory for cold experts and token embeddings.
    HostPinnedRam,
    /// NVMe-backed mmap for random CPU Engram lookups.
    NvmeMmap,
    /// Optional weights omitted from the text-only residency plan.
    Skip,
}

/// A tensor's encoding, file range, and planned memory tier.
#[derive(Debug, Clone)]
pub struct TensorMeta {
    /// Tensor name in its source manifest or GGUF header.
    pub name: String,
    /// Index of the mapped file.
    pub shard_idx: usize,
    /// On-disk format.
    pub dtype: DType,
    /// Dimensions in outermost-first order.
    pub shape: Vec<usize>,
    /// Absolute byte offset within the mapped file.
    pub file_offset: usize,
    /// Encoded tensor length in bytes, excluding alignment padding.
    pub byte_len: usize,
    /// Planned placement for text inference on server60.
    pub tier: MemoryTier,
    /// Whether multibyte values use big-endian order in a standalone GGUF v3 file.
    pub big_endian: bool,
}

#[derive(Debug)]
struct Shard {
    file: File,
    mmap: Mmap,
    has_engram: bool,
}

impl Shard {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open shard {}", path.display()))?;
        // SAFETY: Model checkpoint files are immutable while in use.
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("mmap shard {}", path.display()))?;
        if is_gguf_path(path) {
            ensure!(
                mmap.starts_with(b"GGUF"),
                "invalid GGUF magic in {}",
                path.display()
            );
        }
        Ok(Self {
            file,
            mmap,
            has_engram: false,
        })
    }
}

fn is_gguf_path(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
}

/// Zero-copy mmap view of a Project Maya companion pack or standalone GGUF shards.
#[derive(Debug)]
pub struct GgufWeightStore {
    model_dir: PathBuf,
    shards: Vec<Shard>,
    tensors: HashMap<String, TensorMeta>,
}

/// Weight store used by the server60 provider.
pub type WeightStore = GgufWeightStore;

/// Raw weight bytes by planned placement, before runtime allocations and scratch.
#[derive(Debug, Clone, Default)]
pub struct ResidencySummary {
    /// Bytes planned for each RTX 3090.
    pub vram_bytes: [usize; hw::NUM_GPUS],
    /// Sum of the per-GPU byte counts.
    pub total_vram_bytes: usize,
    /// Bytes planned for pinned host memory.
    pub host_ram_bytes: usize,
    /// Bytes in NVMe-backed Engram tables.
    pub nvme_engram_bytes: usize,
    /// Bytes omitted from the text-only plan.
    pub skipped_bytes: usize,
    /// Number of indexed tensors.
    pub total_tensors: usize,
    /// Number of tensors per storage dtype, including skipped tensors.
    pub dtype_counts: HashMap<DType, usize>,
}

impl GgufWeightStore {
    /// Open the companion pack if present, otherwise discover and map GGUF shards.
    ///
    /// # Errors
    /// Returns an error for missing files, unsupported formats, or invalid tensor ranges.
    pub fn open(model_dir: impl AsRef<Path>, hot_experts_per_layer: usize) -> Result<Self> {
        let model_dir = model_dir.as_ref().to_path_buf();
        let pack_dir = model_dir.join(MAYA_PACK_DIR);
        let manifest_path = pack_dir.join("tensors.txt");
        let (shards, metas) = match fs::read_to_string(&manifest_path) {
            Ok(manifest) => open_maya_pack(&model_dir, &manifest)
                .with_context(|| format!("read Project Maya pack {}", manifest_path.display()))?,
            Err(err) if err.kind() == ErrorKind::NotFound => open_gguf_shards(&model_dir)?,
            Err(err) => {
                return Err(err).with_context(|| format!("read {}", manifest_path.display()));
            }
        };
        let hot_experts = load_expert_profile(&pack_dir, hot_experts_per_layer);
        let store = Self::from_shards(model_dir, shards, metas, |meta| {
            tensor_tier(&meta.name, |layer, expert| {
                hot_experts
                    .as_ref()
                    .map_or(expert < hot_experts_per_layer, |ranks| {
                        ranks
                            .get(layer)
                            .and_then(|row| row.get(expert))
                            .copied()
                            .unwrap_or(false)
                    })
            })
        })?;
        store.advise_engram_random();
        Ok(store)
    }

    fn from_shards(
        model_dir: PathBuf,
        mut shards: Vec<Shard>,
        metas: Vec<TensorMeta>,
        tier: impl Fn(&TensorMeta) -> MemoryTier,
    ) -> Result<Self> {
        let mut tensors = HashMap::with_capacity(metas.len());
        for mut meta in metas {
            let shard = shards.get_mut(meta.shard_idx).with_context(|| {
                format!(
                    "tensor {} references unlisted shard {}",
                    meta.name, meta.shard_idx
                )
            })?;
            ensure!(
                meta.file_offset
                    .checked_add(meta.byte_len)
                    .is_some_and(|end| end <= shard.mmap.len()),
                "tensor {} exceeds shard {} length",
                meta.name,
                meta.shard_idx
            );
            meta.tier = tier(&meta);
            shard.has_engram |= meta.tier == MemoryTier::NvmeMmap;
            let name = meta.name.clone();
            ensure!(!tensors.contains_key(&name), "duplicate tensor {name}");
            tensors.insert(name, meta);
        }
        Ok(Self {
            model_dir,
            shards,
            tensors,
        })
    }

    /// Open the fixed checkpoint symlink with the default expert count.
    ///
    /// # Errors
    /// Returns an error if the symlink or checkpoint is invalid.
    pub fn open_default() -> Result<Self> {
        Self::open(
            ds_config::require_model_dir()?,
            hw::DEFAULT_HOT_EXPERTS_PER_LAYER,
        )
    }

    /// Disable Linux mmap readahead for random-access Engram tables.
    pub fn advise_engram_random(&self) {
        for meta in self
            .tensors
            .values()
            .filter(|m| m.tier == MemoryTier::NvmeMmap)
        {
            let _ = self.shards[meta.shard_idx].mmap.advise_range(
                Advice::Random,
                meta.file_offset,
                meta.byte_len,
            );
        }
    }

    /// Warm Engram pages on a background thread while Linux has at least 48 GiB available.
    pub fn warm_engram_page_cache_bg(&self) {
        let mut read_budget = engram_cache_headroom();
        if read_budget == 0 {
            return;
        }
        let jobs: Vec<_> = self
            .tensors
            .values()
            .filter(|m| m.tier == MemoryTier::NvmeMmap)
            .filter_map(|m| {
                let file = self.shards[m.shard_idx].file.try_clone().ok()?;
                Some((file, m.file_offset, m.byte_len))
            })
            .collect();
        if jobs.is_empty() {
            return;
        }
        let _ = std::thread::Builder::new()
            .name("engram-page-warmer".into())
            .spawn(move || {
                let mut buf = vec![0; 4 * 1024 * 1024];
                for (file, mut offset, mut remaining) in jobs {
                    while remaining > 0 {
                        let headroom = read_budget.min(engram_cache_headroom());
                        if headroom == 0 {
                            return;
                        }
                        let chunk = remaining.min(buf.len()).min(headroom);
                        let Ok(file_offset) = u64::try_from(offset) else {
                            break;
                        };
                        let Ok(nread) = file.read_at(&mut buf[..chunk], file_offset) else {
                            break;
                        };
                        if nread == 0 {
                            break;
                        }
                        offset += nread;
                        remaining -= nread;
                        read_budget -= nread;
                    }
                }
            });
    }

    /// Release mapped pages for non-Engram shards when available host memory is low.
    pub fn drop_non_engram_page_cache(&self) {
        if engram_cache_headroom() != 0 {
            return;
        }
        for shard in self.shards.iter().filter(|s| !s.has_engram) {
            // SAFETY: This is a read-only, immutable file mapping. Pages can be faulted back in.
            let _ = unsafe { shard.mmap.unchecked_advise(UncheckedAdvice::DontNeed) };
            advise_file(&shard.file, 0, 0, POSIX_FADV_DONTNEED);
        }
    }

    /// Return `(shard_idx, file_offset)` for disk-order packing, or maximum values if absent.
    pub fn tensor_disk_order(&self, name: &str) -> (usize, usize) {
        self.get_meta(name)
            .map_or((usize::MAX, usize::MAX), |m| (m.shard_idx, m.file_offset))
    }

    /// Request readahead for the layer's non-Engram weights in each mapped shard.
    pub fn prefetch_layer(&self, layer_id: usize) {
        let mut ranges: HashMap<usize, (usize, usize)> = HashMap::new();
        for meta in self.tensors.values() {
            if meta.tier == MemoryTier::NvmeMmap
                || layer_tensor(&meta.name).map(|(layer, _)| layer) != Some(layer_id)
            {
                continue;
            }
            let shard = &self.shards[meta.shard_idx];
            if shard.has_engram {
                advise_file(
                    &shard.file,
                    meta.file_offset,
                    meta.byte_len,
                    POSIX_FADV_WILLNEED,
                );
                continue;
            }
            let end = meta.file_offset + meta.byte_len;
            ranges
                .entry(meta.shard_idx)
                .and_modify(|(lo, hi)| {
                    *lo = (*lo).min(meta.file_offset);
                    *hi = (*hi).max(end);
                })
                .or_insert((meta.file_offset, end));
        }
        for (shard_idx, (lo, hi)) in ranges {
            advise_file(
                &self.shards[shard_idx].file,
                lo,
                hi - lo,
                POSIX_FADV_WILLNEED,
            );
        }
    }

    /// Checkpoint directory as supplied to the loader.
    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    /// Number of indexed tensors.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether the checkpoint contains zero tensors.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Look up tensor metadata using its on-disk name.
    pub fn get_meta(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name)
    }

    /// Borrow the original tensor bytes directly from the mapped file.
    ///
    /// # Errors
    /// Returns an error if the tensor name is absent.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let meta = self
            .get_meta(name)
            .with_context(|| format!("missing tensor {name}"))?;
        Ok(&self.shards[meta.shard_idx].mmap[meta.file_offset..meta.file_offset + meta.byte_len])
    }

    /// Iterate tensor metadata in unspecified order.
    pub fn iter_metas(&self) -> impl Iterator<Item = &TensorMeta> {
        self.tensors.values()
    }

    /// Sum the encoded bytes in each planned memory tier.
    pub fn residency_summary(&self) -> ResidencySummary {
        let mut summary = ResidencySummary {
            total_tensors: self.len(),
            ..Default::default()
        };
        for meta in self.iter_metas() {
            match meta.tier {
                MemoryTier::GpuVram(gpu) => summary.vram_bytes[usize::from(gpu)] += meta.byte_len,
                MemoryTier::HostPinnedRam => summary.host_ram_bytes += meta.byte_len,
                MemoryTier::NvmeMmap => summary.nvme_engram_bytes += meta.byte_len,
                MemoryTier::Skip => summary.skipped_bytes += meta.byte_len,
            }
            *summary.dtype_counts.entry(meta.dtype).or_default() += 1;
        }
        summary.total_vram_bytes = summary.vram_bytes.iter().sum();
        summary
    }
}

fn engram_cache_headroom() -> usize {
    fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|text| {
            text.lines()
                .find_map(|line| line.strip_prefix("MemAvailable:"))?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        })
        .map_or(0, |kib| {
            usize::try_from(
                kib.saturating_mul(1024)
                    .saturating_sub(ENGRAM_CACHE_RESERVE),
            )
            .unwrap_or(usize::MAX)
        })
}

fn advise_file(file: &File, offset: usize, len: usize, advice: i32) {
    if let (Ok(offset), Ok(len)) = (i64::try_from(offset), i64::try_from(len)) {
        // SAFETY: The borrowed File keeps fd open for the duration of the call.
        unsafe { posix_fadvise(file.as_raw_fd(), offset, len, advice) };
    }
}

fn open_maya_pack(model_dir: &Path, manifest: &str) -> Result<(Vec<Shard>, Vec<TensorMeta>)> {
    let mut files = BTreeMap::new();
    let mut metas = Vec::new();
    for (index, line) in manifest.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        parse_pack_line(line, &mut files, &mut metas)
            .with_context(|| format!("invalid Maya tensor manifest line {}", index + 1))?;
    }
    ensure!(!files.is_empty(), "Maya tensor manifest lists no files");
    let paths = files
        .into_iter()
        .enumerate()
        .map(|(expected, (idx, path))| {
            ensure!(
                idx == expected,
                "Maya tensor manifest is missing file {expected}"
            );
            // Let the OS follow the model directory symlink before resolving any parent components.
            Ok(model_dir.join(path))
        })
        .collect::<Result<Vec<_>>>()?;
    let shards = paths
        .par_iter()
        .map(|path| Shard::open(path))
        .collect::<Result<_>>()?;
    Ok((shards, metas))
}

fn parse_pack_line(
    line: &str,
    files: &mut BTreeMap<usize, PathBuf>,
    metas: &mut Vec<TensorMeta>,
) -> Result<()> {
    if let Some(rest) = line
        .strip_prefix("file ")
        .or_else(|| line.strip_prefix("file\t"))
    {
        let (idx, path) = rest
            .trim_start()
            .split_once(char::is_whitespace)
            .context("missing Maya shard index or path")?;
        let idx = idx.parse()?;
        let path = PathBuf::from(path.trim());
        ensure!(
            !path.as_os_str().is_empty() && path.is_relative(),
            "expected a relative Maya shard path"
        );
        ensure!(
            files.insert(idx, path).is_none(),
            "duplicate Maya shard index {idx}"
        );
        return Ok(());
    }
    let mut fields = line.split_whitespace();
    ensure!(fields.next() == Some("t"), "unknown Maya manifest entry");
    let name = fields.next().context("missing tensor name")?.to_owned();
    let dtype = DType::from_maya_name(fields.next().context("missing tensor dtype")?)?;
    let shard_idx = fields
        .next()
        .context("missing tensor shard index")?
        .parse()?;
    let file_offset = fields
        .next()
        .context("missing tensor byte offset")?
        .parse()?;
    let byte_len = fields
        .next()
        .context("missing tensor byte length")?
        .parse()?;
    let shape = fields
        .map(str::parse)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let expected_len = tensor_shape_byte_len(dtype, &shape)?;
    ensure!(
        byte_len == expected_len,
        "tensor {name} declares {byte_len} bytes, expected {expected_len}"
    );
    metas.push(TensorMeta {
        name,
        shard_idx,
        dtype,
        shape,
        file_offset,
        byte_len,
        tier: MemoryTier::Skip,
        big_endian: false,
    });
    Ok(())
}

fn tensor_shape_byte_len(dtype: DType, shape: &[usize]) -> Result<usize> {
    ensure!(
        shape
            .last()
            .is_some_and(|dim| *dim != 0 && dim.is_multiple_of(dtype.block_elems())),
        "{dtype:?} tensor has an invalid row length: {shape:?}"
    );
    let nelems = shape.iter().try_fold(1usize, |total, &dim| {
        ensure!(dim != 0, "tensor has a zero dimension");
        total
            .checked_mul(dim)
            .context("tensor element count overflow")
    })?;
    dtype.tensor_byte_len(nelems)
}

fn open_gguf_shards(model_dir: &Path) -> Result<(Vec<Shard>, Vec<TensorMeta>)> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(model_dir)
        .with_context(|| format!("read checkpoint directory {}", model_dir.display()))?
    {
        let path = entry?.path();
        if is_gguf_path(&path) {
            paths.push(path);
        }
    }
    paths.sort_unstable();
    ensure!(
        !paths.is_empty(),
        "no GGUF shards in {}",
        model_dir.display()
    );
    let parsed: Result<Vec<_>> = paths
        .par_iter()
        .enumerate()
        .map(|(idx, path)| {
            let shard = Shard::open(path)?;
            let metas = read_gguf_tensors(&shard.mmap, idx, |_, _, _| Ok(false))
                .with_context(|| format!("read GGUF header {}", path.display()))?;
            Ok((shard, metas))
        })
        .collect();
    let mut shards = Vec::with_capacity(paths.len());
    let mut metas = Vec::new();
    for (shard, shard_metas) in parsed? {
        shards.push(shard);
        metas.extend(shard_metas);
    }
    Ok((shards, metas))
}

struct GgufReader<'a> {
    remaining: &'a [u8],
    big_endian: bool,
}

impl<'a> GgufReader<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let (value, remaining) = self
            .remaining
            .split_at_checked(len)
            .context("truncated GGUF header")?;
        self.remaining = remaining;
        Ok(value)
    }

    fn number_bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let (value, remaining) = self
            .remaining
            .split_first_chunk()
            .context("truncated GGUF number")?;
        self.remaining = remaining;
        Ok(*value)
    }

    fn u32(&mut self) -> Result<u32> {
        let bytes = self.number_bytes()?;
        Ok(if self.big_endian {
            u32::from_be_bytes(bytes)
        } else {
            u32::from_le_bytes(bytes)
        })
    }

    fn size(&mut self) -> Result<usize> {
        let bytes = self.number_bytes()?;
        let value = if self.big_endian {
            u64::from_be_bytes(bytes)
        } else {
            u64::from_le_bytes(bytes)
        };
        usize::try_from(value).context("GGUF size exceeds address space")
    }

    fn string_bytes(&mut self) -> Result<&'a [u8]> {
        let len = self.size()?;
        self.take(len)
    }

    fn skip_values(&mut self, kind: u32, count: usize, depth: usize) -> Result<()> {
        let width = match kind {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => {
                for _ in 0..count {
                    self.string_bytes()?;
                }
                return Ok(());
            }
            9 => {
                ensure!(
                    depth < 64,
                    "GGUF metadata arrays exceed 64 levels of nesting"
                );
                for _ in 0..count {
                    let inner_kind = self.u32()?;
                    let inner_count = self.size()?;
                    self.skip_values(inner_kind, inner_count, depth + 1)?;
                }
                return Ok(());
            }
            _ => bail!("invalid GGUF metadata type {kind}"),
        };
        self.take(
            count
                .checked_mul(width)
                .context("GGUF metadata byte length overflow")?,
        )?;
        Ok(())
    }
}

fn read_gguf_tensors(
    bytes: &[u8],
    shard_idx: usize,
    mut read_metadata: impl FnMut(&[u8], u32, &mut GgufReader<'_>) -> Result<bool>,
) -> Result<Vec<TensorMeta>> {
    let mut reader = GgufReader {
        remaining: bytes,
        big_endian: false,
    };
    ensure!(reader.take(4)? == b"GGUF", "invalid GGUF magic");
    let version_bytes = reader.number_bytes()?;
    let version = u32::from_le_bytes(version_bytes);
    if u32::from_be_bytes(version_bytes) == 3 {
        reader.big_endian = true;
    } else {
        ensure!(
            matches!(version, 2 | 3),
            "unsupported GGUF version {version}"
        );
    }
    let tensor_count = reader.size()?;
    let metadata_count = reader.size()?;
    let mut alignment = GGUF_ALIGNMENT;
    for _ in 0..metadata_count {
        let key = reader.string_bytes()?;
        let kind = reader.u32()?;
        if key == b"general.alignment" {
            ensure!(kind == 4, "GGUF general.alignment must be a uint32");
            alignment = usize::try_from(reader.u32()?)?;
            ensure!(
                alignment != 0 && alignment.is_multiple_of(8),
                "invalid GGUF alignment {alignment}"
            );
        } else if !read_metadata(key, kind, &mut reader)? {
            reader.skip_values(kind, 1, 0)?;
        }
    }

    let mut metas = Vec::new();
    for _ in 0..tensor_count {
        let name = std::str::from_utf8(reader.string_bytes()?)?.to_owned();
        let dimension_count = reader.u32()?;
        ensure!(
            (1..=4).contains(&dimension_count),
            "invalid GGUF tensor dimension count for {name}"
        );
        let mut shape = (0..dimension_count)
            .map(|_| reader.size())
            .collect::<Result<Vec<_>>>()?;
        shape.reverse();
        let dtype = DType::from_ggml_id(reader.u32()?).with_context(|| format!("tensor {name}"))?;
        let file_offset = reader.size()?;
        ensure!(
            file_offset.is_multiple_of(alignment),
            "unaligned offset for GGUF tensor {name}"
        );
        let byte_len =
            tensor_shape_byte_len(dtype, &shape).with_context(|| format!("tensor {name}"))?;
        metas.push(TensorMeta {
            name,
            shard_idx,
            dtype,
            shape,
            file_offset,
            byte_len,
            tier: MemoryTier::Skip,
            big_endian: reader.big_endian,
        });
    }
    let header_end = bytes.len() - reader.remaining.len();
    let data_start = header_end
        .checked_next_multiple_of(alignment)
        .context("GGUF data offset overflow")?;
    for meta in &mut metas {
        meta.file_offset = data_start
            .checked_add(meta.file_offset)
            .context("GGUF tensor offset overflow")?;
    }
    Ok(metas)
}

fn layer_tensor(name: &str) -> Option<(usize, &str)> {
    let rest = name
        .strip_prefix("layers.")
        .or_else(|| name.strip_prefix("blk."))?;
    let (layer, tensor) = rest.split_once('.')?;
    Some((layer.parse().ok()?, tensor))
}

fn load_expert_profile(pack_dir: &Path, hot_count: usize) -> Option<Vec<Vec<bool>>> {
    const COUNTS_PER_LAYER: usize = ds41::N_ROUTED_EXPERTS;
    const LAYER_BYTES: usize = COUNTS_PER_LAYER * size_of::<u32>();
    let bytes = fs::read(pack_dir.join("expert-profile.bin")).ok()?;
    // Maya writes raw LE u32 counts, 384 per layer, with optional padded rows for DSpark.
    let trunk_len = ds41::NUM_HIDDEN_LAYERS * LAYER_BYTES;
    let full_len = (ds41::NUM_HIDDEN_LAYERS + ds41::NUM_MTP_LAYERS) * LAYER_BYTES;
    if bytes.len() != trunk_len && bytes.len() != full_len {
        return None;
    }
    Some(
        bytes[..trunk_len]
            .as_chunks::<LAYER_BYTES>()
            .0
            .iter()
            .map(|row| {
                let mut ranked: Vec<_> = row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .enumerate()
                    .map(|(id, &bytes)| (std::cmp::Reverse(u32::from_le_bytes(bytes)), id))
                    .collect();
                ranked.sort_unstable();
                let mut hot = vec![false; COUNTS_PER_LAYER];
                for (_, id) in ranked.into_iter().take(hot_count) {
                    hot[id] = true;
                }
                hot
            })
            .collect(),
    )
}

/// Apply the deterministic expert-ID fallback when no routing profile is available.
pub fn classify_tensor_tier(name: &str, hot_experts_per_layer: usize) -> MemoryTier {
    tensor_tier(name, |_, expert| expert < hot_experts_per_layer)
}

fn tensor_tier(name: &str, is_hot: impl FnOnce(usize, usize) -> bool) -> MemoryTier {
    if name.starts_with("vision.") || name.starts_with("aligner.") || name.starts_with("image_") {
        return MemoryTier::Skip;
    }
    if matches!(name, "embed.weight" | "token_embd.weight") {
        return MemoryTier::HostPinnedRam;
    }
    if let Some((layer, tensor)) = layer_tensor(name) {
        if tensor.starts_with("engram.embed.") || tensor == "engram_embd.weight" {
            return MemoryTier::NvmeMmap;
        }
        if let Some(experts) = tensor.strip_prefix("ffn.experts.") {
            let expert = experts.split('.').next().and_then(|id| id.parse().ok());
            if !expert.is_some_and(|id| is_hot(layer, id)) {
                return MemoryTier::HostPinnedRam;
            }
        }
        // A standalone GGUF can combine a whole layer's experts in one tensor.
        if matches!(
            tensor,
            "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight"
        ) {
            return MemoryTier::HostPinnedRam;
        }
        return MemoryTier::GpuVram(
            u8::try_from(hw::layer_gpu_index(layer)).expect("GPU ordinal fits u8"),
        );
    }
    if let Some((stage, tensor)) = name
        .strip_prefix("mtp.")
        .and_then(|rest| rest.split_once('.'))
        && let Ok(stage) = stage.parse::<usize>()
        && let Some(&gpu) = hw::DSPARK_STAGE_GPUS.get(stage)
    {
        // The final GPU projects the backbone hidden state before seeding the draft stages.
        let gpu = if tensor.starts_with("main_proj.") || tensor.starts_with("main_norm.") {
            hw::NUM_GPUS - 1
        } else {
            gpu
        };
        return MemoryTier::GpuVram(u8::try_from(gpu).expect("GPU ordinal fits u8"));
    }
    let final_gpu = u8::try_from(hw::NUM_GPUS - 1).expect("GPU ordinal fits u8");
    match name {
        "head.weight" | "norm.weight" | "output.weight" | "output_norm.weight" => {
            MemoryTier::GpuVram(final_gpu)
        }
        _ => MemoryTier::GpuVram(0),
    }
}

fn f16_le_to_f32(bytes: [u8; 2]) -> f32 {
    let bits = u32::from(u16::from_le_bytes(bytes));
    let sign = (bits & 0x8000) << 16;
    let mantissa = bits & 0x03ff;
    let exponent = (bits >> 10) & 0x1f;
    match exponent {
        0 => {
            let magnitude =
                f32::from(u16::try_from(mantissa).expect("10-bit mantissa")) * (1.0 / 16_777_216.0);
            f32::from_bits(sign | magnitude.to_bits())
        }
        31 => f32::from_bits(sign | 0x7f80_0000 | (mantissa << 13)),
        _ => f32::from_bits(sign | ((exponent + 112) << 23) | (mantissa << 13)),
    }
}

/// Decode one little-endian GGML `Q6_K` block into 256 FP32 values.
#[inline]
pub fn dequant_q6_k_block(block: &[u8; 210]) -> [f32; 256] {
    let d = f16_le_to_f32([block[208], block[209]]);
    let mut out = [0.0; 256];
    // A 128-value half stores four 32-value groups. Each group has two signed scales.
    for (group, dst) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let half = group / 8;
        let lane = group % 2 * 16;
        let quarter = group % 8 / 2;
        let lo_start = half * 64 + quarter % 2 * 32 + lane;
        let hi_start = half * 32 + lane;
        let low = &block[lo_start..lo_start + 16];
        let high = &block[128 + hi_start..128 + hi_start + 16];
        let scale = d * f32::from(i8::from_ne_bytes([block[192 + group]]));
        for ((value, &lo), &hi) in dst.iter_mut().zip(low).zip(high) {
            let q = ((lo >> (quarter / 2 * 4)) & 15) | (((hi >> (quarter * 2)) & 3) << 4);
            *value = scale * f32::from(i16::from(q) - 32);
        }
    }
    out
}

/// Decode one little-endian GGML `Q8_0` block into 32 FP32 values.
pub fn dequant_q8_0_block(block: &[u8; 34]) -> [f32; 32] {
    let d = f16_le_to_f32([block[0], block[1]]);
    std::array::from_fn(|i| f32::from(i8::from_ne_bytes([block[i + 2]])) * d)
}

/// Decode one little-endian GGML `Q4_K` block into 256 FP32 values.
pub fn dequant_q4_k_block(block: &[u8; 144]) -> [f32; 256] {
    let (header, quants) = block.split_at(16);
    dequant_k_block(header, quants, &[0; 32])
}

/// Decode one little-endian GGML `Q5_K` block into 256 FP32 values.
pub fn dequant_q5_k_block(block: &[u8; 176]) -> [f32; 256] {
    let (header, quants) = block.split_at(16);
    let (high, low) = quants.split_at(32);
    dequant_k_block(header, low, high)
}

fn dequant_k_block(header: &[u8], low: &[u8], high: &[u8]) -> [f32; 256] {
    let d = f16_le_to_f32([header[0], header[1]]);
    let dmin = f16_le_to_f32([header[2], header[3]]);
    let scales = &header[4..16];
    let mut out = [0.0; 256];
    for (group, dst) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let (scale, min) = if group < 4 {
            (scales[group] & 63, scales[group + 4] & 63)
        } else {
            (
                (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4),
                (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4),
            )
        };
        let scale = d * f32::from(scale);
        let min = dmin * f32::from(min);
        let start = group / 2 * 32;
        for ((value, &lo), &hi) in dst.iter_mut().zip(&low[start..start + 32]).zip(high) {
            let q = ((lo >> (group % 2 * 4)) & 15) | (((hi >> group) & 1) << 4);
            *value = scale * f32::from(q) - min;
        }
    }
    out
}

/// Decode one GGML MXFP4 block into 32 FP32 values, using GGML's doubled E2M1 codebook.
pub fn dequant_mxfp4_block(block: &[u8; 17]) -> [f32; 32] {
    const VALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    let e = u32::from(block[0]);
    let half_scale = f32::from_bits(if e < 2 {
        0x0020_0000 << e
    } else {
        (e - 1) << 23
    });
    std::array::from_fn(|i| {
        let packed = block[1 + i % 16];
        let q = (packed >> (i / 16 * 4)) & 15;
        f32::from(VALUES[usize::from(q)]) * half_scale
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: usize = 1 << 30;
    const MIX_ENGRAM_LAYER_1_BYTES: usize = 80_641_295_280;

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Self {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "ds-weights-test-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&dir).expect("create GGUF fixture directory");
            Self(dir)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn gguf_string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend(
            u64::try_from(value.len())
                .expect("string length")
                .to_le_bytes(),
        );
        bytes.extend(value.as_bytes());
    }

    fn gguf_fixture(version: u32, alignment: Option<usize>, name: &str, kind: u32) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(version.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(if alignment.is_some() { 13u64 } else { 0 }.to_le_bytes());
        if let Some(alignment) = alignment {
            gguf_string(&mut bytes, "general.alignment");
            bytes.extend(4u32.to_le_bytes());
            bytes.extend(u32::try_from(alignment).expect("alignment").to_le_bytes());
            for (ty, width) in [
                (0u32, 1),
                (1, 1),
                (2, 2),
                (3, 2),
                (5, 4),
                (6, 4),
                (7, 1),
                (10, 8),
                (11, 8),
                (12, 8),
            ] {
                gguf_string(&mut bytes, &format!("test.type{ty}"));
                bytes.extend(ty.to_le_bytes());
                bytes.resize(bytes.len() + width, 0x01);
            }
            gguf_string(&mut bytes, "test.string");
            bytes.extend(8u32.to_le_bytes());
            gguf_string(&mut bytes, "offset");
            gguf_string(&mut bytes, "test.nested");
            bytes.extend(9u32.to_le_bytes()); // array
            bytes.extend(9u32.to_le_bytes()); // each entry is another array
            bytes.extend(2u64.to_le_bytes());
            bytes.extend(8u32.to_le_bytes()); // first entry is an array of strings
            bytes.extend(2u64.to_le_bytes());
            gguf_string(&mut bytes, "one");
            gguf_string(&mut bytes, "two");
            bytes.extend(3u32.to_le_bytes()); // second entry is an array of i16
            bytes.extend(2u64.to_le_bytes());
            bytes.extend([1, 2, 3, 4]);
        }
        gguf_string(&mut bytes, name);
        bytes.extend(2u32.to_le_bytes());
        bytes.extend(32u64.to_le_bytes()); // GGML stores inner dimension first
        bytes.extend(2u64.to_le_bytes());
        bytes.extend(kind.to_le_bytes());
        let alignment = alignment.unwrap_or(32);
        bytes.extend(
            u64::try_from(alignment)
                .expect("aligned tensor offset")
                .to_le_bytes(),
        );
        bytes.resize(bytes.len().next_multiple_of(alignment) + alignment, 0xFA);
        let len = DType::from_ggml_id(kind)
            .expect("fixture type")
            .tensor_byte_len(64)
            .expect("fixture length");
        bytes.resize(bytes.len() + len, 0x12);
        bytes
    }

    #[test]
    fn maps_sorted_v2_and_v3_gguf_shards_with_metadata_and_aligned_tensors() {
        let dir = TestDir::new();
        let quant = gguf_fixture(3, Some(48), "expert", 8);
        let float = gguf_fixture(2, None, "output_norm.weight", 0);
        fs::write(dir.0.join("b.gguf"), &quant).expect("write v3 GGUF");
        fs::write(dir.0.join("a.gguf"), &float).expect("write v2 GGUF");

        let store = WeightStore::open(&dir.0, 0).expect("map v2 and v3 GGUF");
        assert_eq!(store.len(), 2, "one tensor per shard");
        assert_eq!(
            store.tensor_disk_order("output_norm.weight"),
            (0, float.len() - 256)
        );
        assert_eq!(store.tensor_disk_order("expert"), (1, quant.len() - 68));
        let meta = store.get_meta("expert").expect("quantized tensor metadata");
        assert_eq!(meta.dtype, DType::Q8_0);
        assert_eq!(meta.shape, [2, 32], "tensor shape must be outermost first");
        assert_eq!(meta.file_offset % 48, 0, "custom GGUF alignment");
        assert_eq!(
            store
                .tensor_bytes("expert")
                .expect("quantized tensor bytes"),
            &[0x12; 68]
        );
        assert_eq!(
            store
                .tensor_bytes("output_norm.weight")
                .expect("F32 tensor bytes"),
            &[0x12; 256]
        );
    }

    #[test]
    fn maps_big_endian_v3_headers_and_preserves_raw_tensor_bytes() {
        let dir = TestDir::new();
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_be_bytes());
        bytes.extend(1u64.to_be_bytes());
        bytes.extend(1u64.to_be_bytes());
        bytes.extend(17u64.to_be_bytes());
        bytes.extend(b"general.alignment");
        bytes.extend(4u32.to_be_bytes());
        bytes.extend(32u32.to_be_bytes());
        bytes.extend(1u64.to_be_bytes());
        bytes.extend(b"x");
        bytes.extend(1u32.to_be_bytes());
        bytes.extend(1u64.to_be_bytes());
        bytes.extend(0u32.to_be_bytes());
        bytes.extend(0u64.to_be_bytes());
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes.extend(1.0f32.to_be_bytes());
        fs::write(dir.0.join("be.gguf"), bytes).expect("write big-endian GGUF");
        let store = GgufWeightStore::open(&dir.0, 0).expect("map big-endian GGUF");
        assert!(
            store.get_meta("x").expect("tensor").big_endian,
            "preserve byte order"
        );
        assert_eq!(
            store.tensor_bytes("x").expect("tensor bytes"),
            &1.0f32.to_be_bytes()
        );
    }

    #[test]
    fn rejects_truncated_gguf_tensor_and_bad_pack_shard_magic() {
        let dir = TestDir::new();
        let mut bytes = gguf_fixture(3, None, "x", 0);
        bytes.pop();
        let shard = dir.0.join("weights.gguf");
        fs::write(&shard, &bytes).expect("write truncated shard");
        let err = WeightStore::open(&dir.0, 0).expect_err("truncated tensor accepted");
        assert!(
            err.to_string().contains("exceeds shard 0 length"),
            "{err:#}"
        );

        let pack = dir.0.join(MAYA_PACK_DIR);
        fs::create_dir(&pack).expect("create pack directory");
        fs::write(
            pack.join("tensors.txt"),
            "file 0 weights.gguf\nt x F32 0 0 4 1\n",
        )
        .expect("write Maya manifest");
        bytes[..4].copy_from_slice(b"NOPE");
        fs::write(shard, bytes).expect("write invalid GGUF magic");
        let err = WeightStore::open(&dir.0, 0).expect_err("pack ignored bad GGUF magic");
        assert!(format!("{err:#}").contains("invalid GGUF magic"), "{err:#}");
    }

    #[test]
    fn maya_profile_ranks_experts_per_layer_and_falls_back_for_invalid_length() {
        let dir = TestDir::new();
        let pack = dir.0.join(MAYA_PACK_DIR);
        fs::create_dir(&pack).expect("create pack directory");
        fs::write(dir.0.join("mock.bin"), [0; 32]).expect("write fixture tensor bytes");
        let name0 = "layers.11.ffn.experts.0.w1.weight";
        let name1 = "layers.11.ffn.experts.1.w1.weight";
        fs::write(
            pack.join("tensors.txt"),
            format!("file 0 mock.bin\nt {name0} F32 0 0 4 1\nt {name1} F32 0 4 4 1\n"),
        )
        .expect("write Maya manifest");

        let count_len = ds41::NUM_HIDDEN_LAYERS * ds41::N_ROUTED_EXPERTS * 4;
        let mut counts = vec![0; count_len];
        let offset = (11 * ds41::N_ROUTED_EXPERTS + 1) * 4;
        counts[offset..offset + 4].copy_from_slice(&9u32.to_le_bytes());
        let profile = pack.join("expert-profile.bin");
        fs::write(&profile, counts).expect("write routing counts");
        let load = || {
            let store = WeightStore::open(&dir.0, 1).expect("map expert weights");
            [name0, name1].map(|name| store.get_meta(name).expect("expert metadata").tier)
        };
        assert_eq!(load(), [MemoryTier::HostPinnedRam, MemoryTier::GpuVram(1)]);
        fs::write(profile, b"unknown profile format").expect("replace profile fixture");
        assert_eq!(load(), [MemoryTier::GpuVram(1), MemoryTier::HostPinnedRam]);
    }

    #[test]
    fn dequantizes_signed_nibbles_scales_and_minima() {
        let mut q8 = [0; 34];
        q8[..4].copy_from_slice(&[0, 0x3c, 0x80, 0x7f]);
        assert_eq!(dequant_q8_0_block(&q8)[..2], [-128.0, 127.0]);
        let mut mxfp4 = [0; 17];
        mxfp4[..2].copy_from_slice(&[127, 0xf1]);
        let decoded = dequant_mxfp4_block(&mxfp4);
        assert_eq!([decoded[0], decoded[16]], [0.5, -6.0]);

        let mut q4 = [0; 144];
        q4[..4].copy_from_slice(&[0, 0x3c, 0, 0x38]); // d = 1, dmin = 0.5
        q4[4] = 0x82;
        q4[8] = 0x44;
        q4[12] = 0x23;
        q4[16] = 5;
        q4[80] = 5;
        let decoded = dequant_q4_k_block(&q4);
        assert_eq!([decoded[0], decoded[128]], [8.0, 166.0]);
        let mut q5 = [0; 176];
        q5[..16].copy_from_slice(&q4[..16]);
        q5[48..].copy_from_slice(&q4[16..]);
        q5[16] = 0b0001_0001;
        let decoded = dequant_q5_k_block(&q5);
        assert_eq!([decoded[0], decoded[128]], [40.0, 726.0]);
    }

    #[test]
    fn mix_128g_maps_real_pack_and_fits_weight_budget() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(ds_config::DEFAULT_MODEL_DIR);
        if !dir.exists() {
            return;
        }
        let store =
            WeightStore::open(&dir, hw::DEFAULT_HOT_EXPERTS_PER_LAYER).expect("map Mix-128G");
        let summary = store.residency_summary();
        assert!(
            summary.total_tensors > 45_000,
            "expected a full Maya pack: {summary:?}"
        );
        let table = store
            .get_meta("layers.1.engram.embed.weight")
            .expect("Engram layer 1");
        assert_eq!(table.dtype, DType::Q6_K);
        assert_eq!(table.byte_len, MIX_ENGRAM_LAYER_1_BYTES);
        assert_eq!(table.tier, MemoryTier::NvmeMmap);
        assert_eq!(
            store
                .tensor_bytes(&table.name)
                .expect("borrow Engram mmap")
                .len(),
            MIX_ENGRAM_LAYER_1_BYTES
        );
        for dtype in [
            DType::IQ1_S,
            DType::IQ1_M,
            DType::Q4_K,
            DType::Q5_K,
            DType::Q8_0,
            DType::MXFP4,
        ] {
            assert!(
                summary.dtype_counts.contains_key(&dtype),
                "missing {dtype:?}"
            );
        }
        assert!(
            summary
                .vram_bytes
                .iter()
                .all(|&bytes| bytes > 0 && bytes < 22 * GIB),
            "{summary:?}"
        );
        assert_eq!(
            summary.total_vram_bytes,
            summary.vram_bytes.iter().sum::<usize>()
        );
        assert!(
            summary.host_ram_bytes > 0 && summary.host_ram_bytes < hw::HOST_RAM_GIB * GIB,
            "{summary:?}"
        );
        assert_eq!(summary.nvme_engram_bytes, 161_284_798_500);
        for (tensor, gpu) in [
            ("mtp.0.attn.wkv.weight", 0),
            ("mtp.1.attn.wkv.weight", 2),
            ("mtp.2.attn.wkv.weight", 3),
            ("mtp.0.main_proj.weight", 3),
        ] {
            assert_eq!(classify_tensor_tier(tensor, 0), MemoryTier::GpuVram(gpu));
        }
        assert_eq!(
            store
                .tensor_bytes("layers.0.attn.attn_sink")
                .expect("real mapped tensor")
                .len(),
            256
        );
    }

    #[test]
    fn maya_s_maps_real_pack_when_present() {
        let dir =
            Path::new("/mnt/models-2tb/Maya-data/models/DeepSeek-V4.1-Flash-1017-GGUF/Maya-S");
        if !dir.exists() {
            return;
        }
        let store = WeightStore::open(dir, hw::DEFAULT_HOT_EXPERTS_PER_LAYER).expect("map Maya-S");
        let summary = store.residency_summary();
        assert!(
            summary.total_tensors > 45_000,
            "expected a full Maya-S pack: {summary:?}"
        );
        for dtype in [DType::IQ2_XXS, DType::IQ2_S, DType::IQ3_XXS, DType::Q6_K] {
            assert!(
                summary.dtype_counts.contains_key(&dtype),
                "missing Maya-S dtype {dtype:?}"
            );
        }
        assert_eq!(
            store
                .get_meta("layers.1.engram.embed.weight")
                .expect("Engram layer 1")
                .byte_len,
            MIX_ENGRAM_LAYER_1_BYTES
        );
    }

    #[test]
    fn maya_s_maps_real_standalone_shards_when_present() {
        let dir =
            Path::new("/mnt/models-2tb/Maya-data/models/DeepSeek-V4.1-Flash-1017-GGUF/Maya-S");
        if !dir.exists() {
            return;
        }
        let fixture = TestDir::new();
        for entry in fs::read_dir(dir).expect("list Maya-S shards") {
            let entry = entry.expect("read Maya-S shard entry");
            if is_gguf_path(&entry.path()) {
                std::os::unix::fs::symlink(entry.path(), fixture.0.join(entry.file_name()))
                    .expect("link standalone GGUF fixture");
            }
        }
        let standalone = WeightStore::open(&fixture.0, hw::DEFAULT_HOT_EXPERTS_PER_LAYER)
            .expect("map standalone Maya-S GGUF");
        assert!(
            standalone.len() > 1_000,
            "expected the complete standalone tensor index"
        );
        let table = standalone
            .get_meta("blk.1.engram_embd.weight")
            .expect("raw Engram metadata");
        assert_eq!(table.dtype, DType::Q6_K);
        assert_eq!(table.shape, [384_006_168, 256]);
        assert_eq!(table.byte_len, MIX_ENGRAM_LAYER_1_BYTES);
        assert_eq!(table.tier, MemoryTier::NvmeMmap);
    }
}
