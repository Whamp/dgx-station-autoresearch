//! Project disjoint vocabulary rows on idle peers at the end of the backbone.
use super::*;

const WIDTH: usize = ds41::VOCAB_SIZE / ds_config::hw::NUM_GPUS;
const _: () = assert!(WIDTH * ds_config::hw::NUM_GPUS == ds41::VOCAB_SIZE);

struct Peer {
    gpu: usize,
    weights: DeviceBuf<u8>,
    input: DeviceBuf<u16>,
    scores: DeviceBuf<f32>,
    stream: CudaStream,
    done: CudaEvent,
}

pub(super) struct HeadShards {
    peers: Vec<Peer>,
    local_scores: DeviceBuf<f32>,
    ready: CudaEvent,
    format: DsGgufType,
}

impl HeadShards {
    pub(super) fn load(
        store: &GgufWeightStore,
        device: &RigCluster,
        head: &ProjectionWeight,
    ) -> Result<Option<Self>> {
        if !matches!(head.dtype, DType::Q6_K | DType::Q8_0) {
            return Ok(None);
        }
        ensure!(
            head.n as usize == ds41::VOCAB_SIZE && head.k as usize == ds41::HIDDEN_SIZE,
            "unexpected vocabulary projection dimensions"
        );
        let matrix = store.tensor_bytes("head.weight")?;
        let shard_bytes = WIDTH * head.row_bytes;
        ensure!(
            matrix.len() == shard_bytes * ds_config::hw::NUM_GPUS,
            "invalid vocabulary rows"
        );
        // The head and the first vocabulary shard share the existing owner weights.
        let local_scores = DeviceBuf::alloc(WIDTH * GGUF_DECODE_ROWS)?;
        let ready = CudaEvent::new()?;
        let new_peers = (|| -> Result<Vec<Peer>> {
            let mut peers = Vec::with_capacity(GGUF_HEAD_GPU);
            for gpu in 0..GGUF_HEAD_GPU {
                device.set_device(gpu)?;
                let stream = CudaStream::new()?;
                let begin = (gpu + 1) * shard_bytes;
                peers.push(Peer {
                    gpu,
                    weights: upload(&matrix[begin..begin + shard_bytes], &stream)?,
                    input: DeviceBuf::alloc(ds41::HIDDEN_SIZE * GGUF_DECODE_ROWS)?,
                    scores: DeviceBuf::alloc(WIDTH * GGUF_DECODE_ROWS)?,
                    done: CudaEvent::new()?,
                    stream,
                });
            }
            Ok(peers)
        })();
        device.set_device(GGUF_HEAD_GPU)?;
        let peers = new_peers?;
        info!(
            shard_bytes,
            "Reserved vocabulary shards before expert placement"
        );
        Ok(Some(Self {
            peers,
            local_scores,
            ready,
            format: gguf_format(head.dtype).context("expected native GGUF vocabulary format")?,
        }))
    }

    // For each token, put this rank's complete native FP32 scores back in vocabulary order.
    unsafe fn gather(
        scores: *const f32,
        logits: *mut f32,
        first: usize,
        rows: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        for row in 0..rows {
            // SAFETY: Both buffers contain rows complete for their respective strides.
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memcpy_default(
                        logits.add(row * ds41::VOCAB_SIZE + first).cast(),
                        scores.add(row * WIDTH).cast(),
                        WIDTH * size_of::<f32>(),
                        stream.raw(),
                    )
                },
                "gather vocabulary scores",
            )?;
        }
        Ok(())
    }

    unsafe fn project(
        &self,
        head: &ProjectionWeight,
        input: *const u16,
        logits: *mut f32,
        rows: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        self.ready.record(stream)?;
        let local = if rows == 1 {
            logits
        } else {
            self.local_scores.as_ptr().cast_mut()
        };
        // SAFETY: Each shard contains WIDTH complete GGUF rows from this projection.
        let project = |x, weights, y, s| {
            check_cuda(
                unsafe {
                    ffi::ds_gguf_gemv_f32(
                        self.format as i32,
                        x,
                        weights,
                        y,
                        rows as i32,
                        WIDTH as i32,
                        head.k,
                        s,
                    )
                },
                "project vocabulary rows",
            )
        };
        project(input, head.weight.as_ptr(), local, stream.raw())?;
        if rows > 1 {
            // SAFETY: Each token's first WIDTH logits come from the owner.
            unsafe { Self::gather(local, logits, 0, rows, stream)? };
        }
        let queued = (|| -> Result<()> {
            for peer in &self.peers {
                // SAFETY: Peers use validated ordinals and the rig enables P2P at startup.
                check_cuda(
                    unsafe { ffi::ds_cuda_set_device(peer.gpu as i32) },
                    "select vocabulary peer",
                )?;
                peer.ready_input(&self.ready, input, rows)?;
                let scores = peer.scores.as_ptr().cast_mut();
                project(
                    peer.input.as_ptr(),
                    peer.weights.as_ptr(),
                    scores,
                    peer.stream.raw(),
                )?;
                // SAFETY: Disjoint output offsets, joined before the caller reads or reuses logits.
                unsafe {
                    Self::gather(scores, logits, (peer.gpu + 1) * WIDTH, rows, &peer.stream)?
                };
                peer.done.record(&peer.stream)?;
            }
            Ok(())
        })();
        // SAFETY: Restore the caller's device on both successful and failed peer enqueues.
        check_cuda(
            unsafe { ffi::ds_cuda_set_device(GGUF_HEAD_GPU as i32) },
            "restore vocabulary owner",
        )?;
        queued?;
        for peer in &self.peers {
            peer.done.wait_on(stream)?;
        }
        Ok(())
    }
}

impl Peer {
    fn ready_input(&self, ready: &CudaEvent, input: *const u16, rows: usize) -> Result<()> {
        ready.wait_on(&self.stream)?;
        // SAFETY: The producer supplies complete hidden rows and records ready after their last write.
        check_cuda(
            unsafe {
                ffi::ds_cuda_memcpy_default(
                    self.input.as_ptr().cast_mut().cast(),
                    input.cast(),
                    rows * ds41::HIDDEN_SIZE * size_of::<u16>(),
                    self.stream.raw(),
                )
            },
            "broadcast final hidden rows",
        )
    }
}

impl GgufPipeline {
    /// The head-owning stream supplies complete hidden rows and space for the full vocabulary.
    /// Pass `use_shards = false` when peer GPUs are concurrently executing pipeline stages so
    /// the head projection stays local to GPU 3 instead of contending with peer backbone work.
    pub(super) unsafe fn project_logits(
        &self,
        input: *const u16,
        logits: *mut f32,
        rows: usize,
        use_shards: bool,
        stream: &CudaStream,
    ) -> Result<()> {
        if use_shards
            && let Some(shards) = &self.head_shards
            && (1..=GGUF_DECODE_ROWS).contains(&rows)
        {
            // SAFETY: The shard scratch was reserved for this many rows before placement.
            unsafe { shards.project(&self.head, input, logits, rows, stream) }
        } else {
            // SAFETY: Caller supplies the same contiguous input and output as the normal head.
            check_cuda(
                unsafe {
                    self.head
                        .project_f32(input, logits, rows as i32, stream.raw())
                },
                "native vocabulary projection",
            )
        }
    }
}
