//! Native GGUF expert promotion between completed decode stages on one GPU.
use super::{
    CudaEvent, CudaStream, DeviceBuf, GGUF_DECODE_ROWS, GgufExpertMatrix, GgufExperts,
    PinnedHostBuf, check_cuda, ds41, ffi,
};
use anyhow::{Context, Result, ensure};
use std::sync::Mutex;

const CACHE_SLOTS: usize = 16;
// Larger Maya-S layers leave less host RAM for shadow copies and checkpoint paging.
const LARGE_COLD_LAYER_BYTES: usize = 1 << 30;
type Descriptor = ffi::DsGgufExpertPtrs;

#[derive(Clone, Copy)]
struct Promotion {
    incoming: usize,
    victim_slot: usize,
}

impl Placement {
    fn publish(&mut self, incoming: usize, victim_slot: usize) {
        self.owners[self.spare] = Some(incoming);
        self.owners[victim_slot] = None;
        self.spare = victim_slot;
        self.pending = None;
    }
}

struct Placement {
    heat: Vec<f32>,
    owners: Vec<Option<usize>>,
    spare: usize,
    pending: Option<Promotion>,
    rows_since_decay: usize,
}

pub(super) struct LiveExperts {
    // Old mappings remain readable while the copy stream fills the spare.
    weights: DeviceBuf<u8>,
    pub(super) table: DeviceBuf<Descriptor>,
    original: PinnedHostBuf<Descriptor>,
    slots: PinnedHostBuf<Descriptor>,
    widths: [usize; 3],
    routes: PinnedHostBuf<i32>,
    ready: CudaEvent,
    placement: Mutex<Placement>,
}

impl LiveExperts {
    // Keep the highest-ranked experts fixed. All cache entries keep a host copy.
    // The spare and occupied slots come from the layer's existing VRAM budget.
    pub(super) fn reserve(
        entries: &[[GgufExpertMatrix<'_>; 3]],
        hot: &mut [bool],
        profile: &[u32],
        large_layer_slots: usize,
    ) -> Vec<usize> {
        let mut eligible: Vec<_> = (0..hot.len()).filter(|&i| hot[i]).collect();
        if eligible.len() < 2 || eligible.len() == hot.len() {
            return Vec::new();
        }
        let first = &entries[0];
        if !entries.iter().all(|row| {
            row.iter()
                .zip(first)
                .all(|(a, b)| a.bytes.len() == b.bytes.len() && a.format == b.format)
        }) {
            return Vec::new();
        }
        eligible.sort_unstable_by_key(|&i| (profile[i], std::cmp::Reverse(i)));
        let bytes_per_expert: usize = first
            .iter()
            .map(|m| m.bytes.len().next_multiple_of(16))
            .sum();
        let cold_bytes = (hot.len() - eligible.len()) * bytes_per_expert;
        let limit = if cold_bytes >= LARGE_COLD_LAYER_BYTES {
            large_layer_slots
        } else {
            CACHE_SLOTS
        };
        eligible.truncate(limit);
        for &i in &eligible {
            hot[i] = false;
        }
        eligible.reverse();
        eligible
    }

    pub(super) fn new(
        experts: &GgufExperts,
        selected: &[usize],
        widths: [usize; 3],
        profile: &[u32],
        stream: &CudaStream,
    ) -> Result<Self> {
        let strides = widths.map(|w| w.next_multiple_of(16));
        let bytes: usize = strides.iter().sum();
        let weights = DeviceBuf::<u8>::alloc(selected.len() * bytes)?;
        let mut descriptors = experts.host_table.clone();
        let slots: Vec<_> = selected
            .iter()
            .enumerate()
            .map(|(i, &e)| {
                let base = weights.as_ptr().wrapping_add(i * bytes);
                Descriptor {
                    w1: base,
                    w2: base.wrapping_add(strides[0]),
                    w3: base.wrapping_add(strides[0] + strides[1]),
                    is_vram: 1,
                    ..descriptors[e]
                }
            })
            .collect();
        let spare = selected.len() - 1;
        let mut owners = vec![None; selected.len()];
        for (slot, &e) in selected[..spare].iter().enumerate() {
            Self::copy_weights(descriptors[e], slots[slot], widths, stream)?;
            descriptors[e] = slots[slot];
            owners[slot] = Some(e);
        }
        let total: f64 = profile.iter().map(|&v| f64::from(v)).sum();
        let heat = profile
            .iter()
            .map(|&v| crate::nums::round_to_f32(512.0 * f64::from(v) / total.max(1.0)))
            .collect();
        let table = DeviceBuf::from_slice(&descriptors, stream)?;
        stream.sync()?;
        Ok(Self {
            weights,
            table,
            original: PinnedHostBuf::from_slice(&experts.host_table)?,
            slots: PinnedHostBuf::from_slice(&slots)?,
            widths,
            routes: PinnedHostBuf::alloc(GGUF_DECODE_ROWS * ds41::NUM_EXPERTS_PER_TOK)?,
            ready: CudaEvent::new()?,
            placement: Mutex::new(Placement {
                heat,
                owners,
                spare,
                pending: None,
                rows_since_decay: 0,
            }),
        })
    }

    fn copy_weights(
        src: Descriptor,
        dst: Descriptor,
        widths: [usize; 3],
        stream: &CudaStream,
    ) -> Result<()> {
        for ((src, dst), bytes) in [src.w1, src.w2, src.w3]
            .into_iter()
            .zip([dst.w1, dst.w2, dst.w3])
            .zip(widths)
        {
            check_cuda(
                // SAFETY: source is permanent pinned backing. Destination is an
                // unpublished slot of equal shape on the stream's owning device.
                unsafe {
                    ffi::ds_cuda_memcpy_h2d(dst.cast_mut().cast(), src.cast(), bytes, stream.raw())
                },
                "promote native GGUF weights",
            )?;
        }
        Ok(())
    }

    pub(super) fn route_output(&self) -> *mut i32 {
        self.routes.as_ptr().cast_mut()
    }

    pub(super) fn record_routes(
        &self,
        ids: &DeviceBuf<i32>,
        rows: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let n = rows * ds41::NUM_EXPERTS_PER_TOK;
        ensure!(
            n <= self.routes.len() && n <= ids.len(),
            "GGUF decode route buffer too small"
        );
        // SAFETY: captured addresses stay fixed for this layer. The host reads
        // this window only after the decode stage has joined.
        check_cuda(
            unsafe {
                ffi::ds_cuda_memcpy_d2h(
                    self.routes.as_ptr().cast_mut().cast(),
                    ids.as_ptr().cast(),
                    n * size_of::<i32>(),
                    stream.raw(),
                )
            },
            "record GGUF decode routes",
        )
    }

    fn publish(&self, id: usize, src: *const Descriptor, stream: &CudaStream) -> Result<()> {
        // SAFETY: both pinned descriptor arrays are immutable. The previous
        // stage already joined and the next graph runs on this same stream.
        check_cuda(
            unsafe {
                ffi::ds_cuda_memcpy_h2d(
                    self.table.as_ptr().wrapping_add(id).cast_mut().cast(),
                    src.cast(),
                    size_of::<Descriptor>(),
                    stream.raw(),
                )
            },
            "publish GGUF expert mapping",
        )
    }

    /// Returns (routes, VRAM hits, committed promotions, queued upload bytes).
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "the pipeline stage in pipeline.rs passes this flag; an enum would change that caller"
    )]
    pub(super) fn observe(
        &self,
        rows: usize,
        allow_copy: bool,
        compute: &CudaStream,
        transfer: &CudaStream,
    ) -> Result<[u64; 4]> {
        let mut p = self
            .placement
            .lock()
            .map_err(|_| anyhow::anyhow!("GGUF expert placement lock poisoned"))?;
        let ids = &self.routes.as_slice()[..rows * ds41::NUM_EXPERTS_PER_TOK];
        let mut candidate = None;
        let mut hits = 0;
        for &id in ids {
            let id = usize::try_from(id)?;
            let heat = p
                .heat
                .get_mut(id)
                .context("invalid live GGUF expert route")?;
            *heat += 1.0;
            if self.original.as_slice()[id].is_vram != 0 || p.owners.contains(&Some(id)) {
                hits += 1;
            } else if candidate.is_none_or(|prev: usize| p.heat[id] > p.heat[prev]) {
                candidate = Some(id);
            }
        }
        p.rows_since_decay += rows;
        if p.rows_since_decay >= 256 {
            p.rows_since_decay -= 256;
            for heat in &mut p.heat {
                *heat *= 0.9;
            }
        }
        let mut stats = [crate::nums::count_u64(ids.len()), hits, 0, 0];
        if p.pending.is_some() && self.ready.is_complete()? {
            let swap = p.pending.context("missing GGUF promotion")?;
            let spare = p.spare;
            let old = p.owners[swap.victim_slot].context("empty GGUF eviction slot")?;
            self.publish(old, self.original.as_ptr().wrapping_add(old), compute)?;
            self.publish(
                swap.incoming,
                self.slots.as_ptr().wrapping_add(spare),
                compute,
            )?;
            p.publish(swap.incoming, swap.victim_slot);
            stats[2] += 1;
        }
        if let Some(incoming) = candidate
            && allow_copy
            && p.pending.is_none()
            && !p.owners.contains(&Some(incoming))
            && let Some((victim_slot, cold)) = p
                .owners
                .iter()
                .enumerate()
                .filter_map(|(i, e)| e.map(|e| (i, p.heat[e])))
                .min_by(|a, b| a.1.total_cmp(&b.1))
            && p.heat[incoming] > 1.25 * cold + 1.0
        {
            Self::copy_weights(
                self.original.as_slice()[incoming],
                self.slots.as_slice()[p.spare],
                self.widths,
                transfer,
            )?;
            self.ready.record(transfer)?;
            p.pending = Some(Promotion {
                incoming,
                victim_slot,
            });
            stats[3] = crate::nums::count_u64(self.widths.iter().sum::<usize>());
        }
        Ok(stats)
    }

    pub(super) fn prefill_descriptors(&self) -> Result<Vec<Descriptor>> {
        // CPU-dispatched prefill GEMMs need the same pointers as GPU-dispatched groups.
        // Placement changes only between completed passes. Kernels load the matrices
        // from their permanent allocations, so the launch-time snapshot is short lived.
        let placement = self
            .placement
            .lock()
            .map_err(|_| anyhow::anyhow!("GGUF expert placement lock poisoned"))?;
        let mut descriptors = self.original.as_slice().to_vec();
        for (slot, &expert) in placement.owners.iter().enumerate() {
            if let Some(id) = expert {
                descriptors[id] = self.slots.as_slice()[slot];
            }
        }
        Ok(descriptors)
    }

    pub(super) fn resident(&self, id: usize) -> Result<bool> {
        let p = self
            .placement
            .lock()
            .map_err(|_| anyhow::anyhow!("GGUF expert placement lock poisoned"))?;
        Ok(self
            .original
            .as_slice()
            .get(id)
            .context("invalid profiled expert")?
            .is_vram
            != 0
            || p.owners.contains(&Some(id)))
    }

    pub(super) fn capacity(&self) -> usize {
        self.weights.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    #[test]
    fn reserve_preserves_hot_experts_and_rejects_incompatible_cold_weights() {
        use super::super::DsGgufType;

        let mut entries: Vec<_> = (0..20)
            .map(|i| {
                std::array::from_fn(|projection| GgufExpertMatrix {
                    format: DsGgufType::IQ1_S,
                    bytes: &[0],
                    disk_order: (i, projection),
                })
            })
            .collect();
        let profile: Vec<_> = (0..20).collect();
        let original: Vec<_> = (0..20).map(|i| i < 19).collect();
        let mut hot = original.clone();
        let slots = LiveExperts::reserve(&entries, &mut hot, &profile, 4);
        assert_eq!(slots, (0..16).rev().collect::<Vec<_>>());
        assert_eq!(&hot[16..], &[true, true, true, false]);
        assert!(hot[..16].iter().all(|&v| !v));

        // The cold expert can be promoted later, so it must fit the same layout.
        entries[19][2].format = DsGgufType::IQ1_M;
        let mut hot = original.clone();
        assert_eq!(
            LiveExperts::reserve(&entries, &mut hot, &profile, 4),
            Vec::<usize>::new()
        );
        assert_eq!(hot, original);
    }

    #[test]
    fn large_cold_layer_limits_the_pinned_shadow() {
        let weights = vec![0u8; 1 << 20];
        let entries: Vec<_> = (0..384)
            .map(|i| {
                std::array::from_fn(|projection| GgufExpertMatrix {
                    format: super::super::DsGgufType::IQ2_XXS,
                    bytes: &weights,
                    disk_order: (i, projection),
                })
            })
            .collect();
        for limit in [4, 8] {
            let mut hot: Vec<_> = (0..384).map(|i| i < 20).collect();
            let slots = LiveExperts::reserve(&entries, &mut hot, &[0; 384], limit);
            assert_eq!(slots.len(), limit);
            assert_eq!(hot.iter().filter(|&&resident| resident).count(), 20 - limit);
        }
    }

    #[test]
    fn everystate_conform_gguf_live_experts() -> Result<()> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../specs");
        let path =
            std::env::temp_dir().join(format!("gguf-live-experts-{}.jsonl", std::process::id()));
        let mut trace = std::fs::File::create(&path)?;
        let mut state = Placement {
            heat: vec![],
            owners: vec![Some(0), None],
            spare: 1,
            pending: None,
            rows_since_decay: 0,
        };
        let mut record = |p: &Placement, writing: usize, ready: bool, read: usize| -> Result<()> {
            let active = p
                .owners
                .iter()
                .position(Option::is_some)
                .context("no active slot")?;
            writeln!(
                trace,
                r#"{{"state":{{"active":{active},"spare":{},"writing":{writing},"ready":{ready},"readSlot":{read}}}}}"#,
                p.spare
            )?;
            Ok(())
        };
        record(&state, 2, false, 2)?;
        for incoming in 1..=3 {
            let victim = 1 - state.spare;
            record(&state, state.spare, false, 2)?;
            record(&state, state.spare, false, victim)?;
            record(&state, 2, true, victim)?;
            record(&state, 2, true, 2)?;
            state.publish(incoming, victim);
            ensure!(
                state.owners[1 - victim] == Some(incoming),
                "promotion did not publish the incoming expert"
            );
            record(&state, 2, false, 2)?;
        }
        drop(trace);
        let output = std::process::Command::new("everystate")
            .arg("conform")
            .arg("-config")
            .arg(root.join("GgufLiveExperts.cfg"))
            .arg("-trace")
            .arg(&path)
            .arg(root.join("GgufLiveExperts.tla"))
            .output();
        std::fs::remove_file(path)?;
        let output = output?;
        ensure!(
            output.status.success(),
            "GGUF expert trace diverged: {} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    }
}
