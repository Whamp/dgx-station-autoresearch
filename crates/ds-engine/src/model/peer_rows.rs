//! Exact output-row splits of the Mix-128G attention projections for single-stream decode.
use super::{
    CudaEvent, CudaStream, DType, DeviceBuf, DsGgufType, GgufWeightStore, ProjectionWeight,
    Result, RigCluster, check_cuda, ds41, ensure, ffi, info, tensor_meta, upload,
};
use crate::nums::{count_i32, gguf_abi_id, idx_usize};

const OUTPUT_INPUT: usize = ds41::O_GROUPS * ds41::O_LORA_RANK;
const HALF_QUERY_ROWS: usize = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / 2;

#[derive(Clone, Copy)]
pub(super) enum AttentionProjection {
    Query,
    Output,
}

pub(super) struct PeerRows {
    owner: usize,
    peer: usize,
    first_layer: usize,
    queries: Vec<DeviceBuf<u8>>,
    outputs: Vec<DeviceBuf<u8>>,
    input: DeviceBuf<u16>,
    output: DeviceBuf<u16>,
    stream: CudaStream,
    ready: CudaEvent,
    done: CudaEvent,
}

impl PeerRows {
    pub(super) fn load(
        owner: usize,
        store: &GgufWeightStore,
        device: &RigCluster,
    ) -> Result<Option<Self>> {
        let (first_layer, end) = ds_config::hw::PIPELINE_LAYER_RANGES[owner];
        let matrices = [
            ("wq_b", 2 * HALF_QUERY_ROWS, ds41::Q_LORA_RANK),
            ("wo_b", ds41::HIDDEN_SIZE, OUTPUT_INPUT),
        ];
        for layer in first_layer..end {
            for (part, n, k) in matrices {
                let meta = tensor_meta(store, &format!("layers.{layer}.attn.{part}.weight"))?;
                if meta.dtype != DType::Q4_K || meta.shape != [n, k] {
                    return Ok(None);
                }
            }
        }
        device.set_device(owner)?;
        let ready = CudaEvent::new()?;
        let peer = owner ^ 1;
        device.set_device(peer)?;
        let result = (|| -> Result<Self> {
            let stream = CudaStream::new()?;
            let mut queries = Vec::with_capacity(end - first_layer);
            let mut outputs = Vec::with_capacity(end - first_layer);
            for layer in first_layer..end {
                for ((part, n, k), dest) in matrices.into_iter().zip([&mut queries, &mut outputs]) {
                    let name = format!("layers.{layer}.attn.{part}.weight");
                    let bytes = store.tensor_bytes(&name)?;
                    let half = (n / 2) * DType::Q4_K.tensor_byte_len(k)?;
                    ensure!(bytes.len() == 2 * half, "invalid Q4_K row count for {name}");
                    dest.push(upload(&bytes[half..], &stream)?);
                }
            }
            let peer_bytes: usize = queries.iter().chain(&outputs).map(DeviceBuf::len).sum();
            info!(
                owner,
                peer, peer_bytes, "Reserved peer attention rows before expert placement"
            );
            Ok(Self {
                owner,
                peer,
                first_layer,
                queries,
                outputs,
                input: DeviceBuf::alloc(OUTPUT_INPUT.max(ds41::Q_LORA_RANK))?,
                output: DeviceBuf::alloc(HALF_QUERY_ROWS.max(ds41::HIDDEN_SIZE / 2))?,
                stream,
                ready,
                done: CudaEvent::new()?,
            })
        })();
        device.set_device(owner)?;
        result.map(Some)
    }

    /// Input and output are the complete stage-local BF16 rows. Every reuse of
    /// this lane is ordered by the owner's stage stream and the return event.
    pub(super) unsafe fn project(
        &self,
        layer: usize,
        which: AttentionProjection,
        local: &ProjectionWeight,
        input: *const u16,
        output: *mut u16,
        stage: &CudaStream,
    ) -> Result<()> {
        let weights = match which {
            AttentionProjection::Query => &self.queries,
            AttentionProjection::Output => &self.outputs,
        };
        let half_rows = local.n / 2;
        self.ready.record(stage)?;
        check_cuda(
            // SAFETY: The caller supplies one complete input row and a complete output row for
            // this projection; the first half of the output rows is written on `stage`.
            unsafe { local.project_rows(input, output, 1, 0, half_rows, stage.raw()) },
            "local attention projection rows",
        )?;
        check_cuda(
            // SAFETY: Both ordinals were validated when the rig loaded this lane.
            unsafe { ffi::ds_cuda_set_device(count_i32(self.peer)) },
            "select attention projection peer",
        )?;
        let queued = (|| -> Result<()> {
            self.ready.wait_on(&self.stream)?;
            // Both devices enable peer access before loading. Each row copy is
            // contiguous and captured with its producing kernel in the graph.
            check_cuda(
                // SAFETY: The peer input buffer holds the larger of both projection input widths,
                // and the caller's input row holds `local.k` values. The copy waits on `ready`,
                // which the owner recorded after the producer of `input`.
                unsafe {
                    ffi::ds_cuda_memcpy_default(
                        self.input.as_ptr().cast_mut().cast(),
                        input.cast(),
                        idx_usize(local.k) * size_of::<u16>(),
                        self.stream.raw(),
                    )
                },
                "copy attention projection input to peer",
            )?;
            check_cuda(
                // SAFETY: `load` uploaded the second half of this layer's Q4_K rows for both
                // projections, and the peer buffers hold one input row and `half_rows` outputs.
                // The kernel runs on the peer stream after the input copy above.
                unsafe {
                    ffi::ds_gguf_gemv_bf16(
                        gguf_abi_id(DsGgufType::Q4_K),
                        self.input.as_ptr(),
                        weights[layer - self.first_layer].as_ptr(),
                        self.output.as_ptr().cast_mut(),
                        1,
                        half_rows,
                        local.k,
                        self.stream.raw(),
                    )
                },
                "peer attention projection rows",
            )?;
            let peer_half = output.wrapping_add(idx_usize(half_rows));
            check_cuda(
                // SAFETY: The caller's output row holds `2 * half_rows` values, so the second half
                // starts at `half_rows`. The copy follows the peer kernel on the peer stream, and
                // the owner waits on `done` before reading the output.
                unsafe {
                    ffi::ds_cuda_memcpy_default(
                        peer_half.cast(),
                        self.output.as_ptr().cast(),
                        idx_usize(half_rows) * size_of::<u16>(),
                        self.stream.raw(),
                    )
                },
                "gather peer attention projection rows",
            )?;
            self.done.record(&self.stream)
        })();
        check_cuda(
            // SAFETY: Restores the validated owner ordinal on both success and failure.
            unsafe { ffi::ds_cuda_set_device(count_i32(self.owner)) },
            "select attention projection owner",
        )?;
        queued?;
        self.done.wait_on(stage)
    }
}
