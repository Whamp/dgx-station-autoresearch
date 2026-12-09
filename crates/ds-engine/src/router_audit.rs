use std::io::{Read, Write};

use anyhow::{Context, Result, ensure};
use ds_config::ds41::{N_ROUTED_EXPERTS, NUM_EXPERTS_PER_TOK, NUM_HIDDEN_LAYERS};
use ds_cuda::{CudaStream, DeviceBuf, PinnedHostBuf, check_cuda, ffi};

/// Records or replays a single sequence's top-k expert IDs and weights.
///
/// The on-disk layout is layer-major, then token position, then router rank.
/// All little-endian i32 IDs precede the equally sized array of f32 weights.
#[derive(Debug)]
pub struct GgufRouterAudit {
    tokens: usize,
    replay: bool,
    ids: PinnedHostBuf<i32>,
    weights: PinnedHostBuf<f32>,
}

impl GgufRouterAudit {
    /// Reserve slots for every layer and teacher position. Missing rows are detected on write.
    ///
    /// # Errors
    ///
    /// Returns an error when `tokens` is zero, the trace size overflows, or pinned host
    /// allocation fails.
    pub fn capture(tokens: usize) -> Result<Self> {
        ensure!(tokens > 0, "GGUF router trace has no tokens");
        let elems = tokens
            .checked_mul(NUM_HIDDEN_LAYERS * NUM_EXPERTS_PER_TOK)
            .ok_or_else(|| anyhow::anyhow!("GGUF router trace is too large"))?;
        let mut ids = PinnedHostBuf::alloc(elems)?;
        ids.as_mut_slice().fill(-1);
        Ok(Self {
            tokens,
            replay: false,
            ids,
            weights: PinnedHostBuf::alloc(elems)?,
        })
    }

    /// Load and validate the next complete sequence of reference routes.
    ///
    /// # Errors
    ///
    /// Returns an error when allocation fails, `input` ends early or fails to read, or the
    /// loaded routes are missing or invalid.
    pub fn read(tokens: usize, input: &mut impl Read) -> Result<Self> {
        let mut trace = Self::capture(tokens)?;
        let mut bytes = vec![0; trace.ids.as_slice().len() * 4];
        input.read_exact(&mut bytes)?;
        for (id, bytes) in trace
            .ids
            .as_mut_slice()
            .iter_mut()
            .zip(bytes.as_chunks::<4>().0)
        {
            *id = i32::from_le_bytes(*bytes);
        }
        input.read_exact(&mut bytes)?;
        for (weight, bytes) in trace
            .weights
            .as_mut_slice()
            .iter_mut()
            .zip(bytes.as_chunks::<4>().0)
        {
            *weight = f32::from_le_bytes(*bytes);
        }
        trace.validate()?;
        trace.replay = true;
        Ok(trace)
    }

    /// Save a complete reference trace after the teacher-forced pass has returned.
    ///
    /// # Errors
    ///
    /// Returns an error when the trace has missing or invalid routes, or writing to `output`
    /// fails.
    pub fn write(&self, output: &mut impl Write) -> Result<()> {
        self.validate()?;
        let mut bytes = vec![0; self.ids.as_slice().len() * 4];
        for (bytes, id) in bytes
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(self.ids.as_slice())
        {
            *bytes = id.to_le_bytes();
        }
        output.write_all(&bytes)?;
        for (bytes, weight) in bytes
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(self.weights.as_slice())
        {
            *bytes = weight.to_le_bytes();
        }
        output.write_all(&bytes)?;
        Ok(())
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.ids
                .as_slice()
                .as_chunks::<NUM_EXPERTS_PER_TOK>()
                .0
                .iter()
                .all(|row| row
                    .iter()
                    .enumerate()
                    .all(|(rank, &id)| (0..crate::nums::count_i32(N_ROUTED_EXPERTS)).contains(&id)
                        && !row[..rank].contains(&id)))
                && self
                    .weights
                    .as_slice()
                    .iter()
                    .all(|weight| weight.is_finite() && *weight >= 0.0),
            "GGUF router trace contains missing or invalid routes"
        );
        Ok(())
    }

    /// Queue the audit copy on the same stream that produces and consumes the routes.
    pub(crate) fn transfer_routes(
        &self,
        layer: usize,
        positions: &[i32],
        ids: &DeviceBuf<i32>,
        weights: &DeviceBuf<f32>,
        stream: &CudaStream,
    ) -> Result<()> {
        let first = crate::nums::idx_usize(
            *positions
                .first()
                .context("GGUF router trace received no positions")?,
        );
        ensure!(
            layer < NUM_HIDDEN_LAYERS
                && first < self.tokens
                && positions.len() <= self.tokens - first
                && positions
                    .iter()
                    .copied()
                    .eq((first..first + positions.len()).map(crate::nums::count_i32)),
            "GGUF router trace requires contiguous positions in one teacher sequence"
        );
        let offset = (layer * self.tokens + first) * NUM_EXPERTS_PER_TOK;
        let elems = positions.len() * NUM_EXPERTS_PER_TOK;
        ensure!(
            elems <= ids.len() && elems <= weights.len(),
            "GGUF router trace exceeds route scratch"
        );
        let bytes = elems * size_of::<i32>();
        // Each layer belongs to one GPU and teacher batches use disjoint positions. The
        // evaluator retains the pinned trace until all stage handoffs finish (or the forward
        // pass drains streams after an error).
        let copy = |host: *const std::ffi::c_void, device: *const std::ffi::c_void| {
            if self.replay {
                // SAFETY: `host` points at `bytes` bytes inside the pinned trace (bounds
                // checked below) and `device` at the route scratch, which holds at least
                // `elems` entries (checked above). The copy is ordered on `stream`, the stream
                // that consumes the routes, and the trace outlives it (see above).
                unsafe { ffi::ds_cuda_memcpy_h2d(device.cast_mut(), host, bytes, stream.raw()) }
            } else {
                // SAFETY: as for the replay copy; here the device scratch is read and the
                // pinned trace rows for this layer and these positions are written. No host
                // reference reads them until the pass has drained the streams.
                unsafe { ffi::ds_cuda_memcpy_d2h(host.cast_mut(), device, bytes, stream.raw()) }
            }
        };
        // SAFETY: `offset + elems` stays inside the trace: `layer < NUM_HIDDEN_LAYERS` and
        // `first + positions.len() <= self.tokens` (both checked above), so
        // `offset + elems <= NUM_HIDDEN_LAYERS * self.tokens * NUM_EXPERTS_PER_TOK`, which is
        // the length of `self.ids`.
        let host_ids = unsafe { self.ids.as_ptr().add(offset) };
        check_cuda(copy(host_ids.cast(), ids.as_ptr().cast()), "GGUF router trace IDs")?;
        // SAFETY: `self.weights` has the same length as `self.ids`, so the bound above holds.
        let host_weights = unsafe { self.weights.as_ptr().add(offset) };
        check_cuda(
            copy(host_weights.cast(), weights.as_ptr().cast()),
            "GGUF router trace weights",
        )
    }
}
