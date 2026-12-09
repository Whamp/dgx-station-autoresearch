//! GPU-only SM86 kernel and `PCIe` transfer benchmarks for an idle server60 rig.

use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use ds_config::hw;
use ds_cuda::{CudaStream, DeviceBuf, DsGgufType, PinnedHostBuf, RigCluster, check_cuda, ffi};
use ds_weights::DType;
use half::bf16;
use serde::Serialize;

use crate::nums::{count_f64, count_i32, gguf_format_code, idx_usize};

#[derive(Debug, Serialize)]
pub(super) struct KernelBenchResult {
    pub(super) name: String,
    pub(super) tier: &'static str,
    pub(super) iters: usize,
    pub(super) avg_us: f64,
    pub(super) effective_gb_s: f64,
}

type GgufGemv =
    unsafe extern "C" fn(*const u16, *const u8, *mut u16, i32, i32, i32, ffi::DsStream) -> i32;

pub(super) fn bench_sm86_kernels(deadline: Instant) -> Result<Vec<KernelBenchResult>> {
    // SAFETY: Called on the main thread before starting server or request threads.
    unsafe { RigCluster::configure_visibility()? };
    let rig = RigCluster::init()?;
    let stream = rig.create_stream()?;
    let mut results = bench_gguf_gemv(&stream, deadline)?;
    bench_gguf_prefill(&stream, deadline, &mut results)?;
    bench_pcie_transfers(&rig, deadline, &mut results)?;
    Ok(results)
}

fn bench_gguf_gemv(stream: &CudaStream, deadline: Instant) -> Result<Vec<KernelBenchResult>> {
    // Expert projection shape used by DeepSeek-V4.1-Flash-1017.
    const OUTPUT_DIM: i32 = 2304;
    const INPUT_DIM: i32 = 5120;
    const KERNELS: [(&str, DType, GgufGemv); 7] = [
        (
            "gguf_iq1_s_gemv_bf16",
            DType::IQ1_S,
            ffi::ds_gguf_iq1_s_gemv_bf16,
        ),
        (
            "gguf_q4_k_gemv_bf16",
            DType::Q4_K,
            ffi::ds_gguf_q4_k_gemv_bf16,
        ),
        (
            "gguf_q5_k_gemv_bf16",
            DType::Q5_K,
            ffi::ds_gguf_q5_k_gemv_bf16,
        ),
        (
            "gguf_q6_k_gemv_bf16",
            DType::Q6_K,
            ffi::ds_gguf_q6_k_gemv_bf16,
        ),
        (
            "gguf_iq1_m_gemv_bf16",
            DType::IQ1_M,
            ffi::ds_gguf_iq1_m_gemv_bf16,
        ),
        (
            "gguf_iq2_xxs_gemv_bf16",
            DType::IQ2_XXS,
            ffi::ds_gguf_iq2_xxs_gemv_bf16,
        ),
        (
            "gguf_q8_0_gemv_bf16",
            DType::Q8_0,
            ffi::ds_gguf_q8_0_gemv_bf16,
        ),
    ];

    let activation = vec![bf16::ONE.to_bits(); 8 * idx_usize(INPUT_DIM)];
    let input = DeviceBuf::from_slice(&activation, stream)?;
    let mut output = DeviceBuf::<u16>::alloc(8 * idx_usize(OUTPUT_DIM))?;
    stream.sync()?;

    let mut results = Vec::new();
    for (name, dtype, gemv) in KERNELS {
        ensure!(
            Instant::now() < deadline,
            "SM86 GEMV benchmark deadline exceeded"
        );
        let bytes = dtype.tensor_byte_len(idx_usize(OUTPUT_DIM * INPUT_DIM))?;
        let encoded = vec![0x22u8; bytes];
        let weights = DeviceBuf::from_slice(&encoded, stream)?;
        stream.sync()?;
        for rows in 1..=8 {
            results.push(measure_gpu_work(
                format!("{name}_m{rows}"),
                "GPU 0 device weights (warm)",
                bytes,
                stream,
                || {
                    // SAFETY: The buffers are on GPU 0 and hold up to eight rows.
                    // All buffers outlive stream sync.
                    let status = unsafe {
                        gemv(
                            input.as_ptr(),
                            weights.as_ptr(),
                            output.as_mut_ptr(),
                            rows,
                            OUTPUT_DIM,
                            INPUT_DIM,
                            stream.raw(),
                        )
                    };
                    check_cuda(status, name)
                },
            )?);
        }
    }
    Ok(results)
}

fn bench_gguf_prefill(
    stream: &CudaStream,
    deadline: Instant,
    results: &mut Vec<KernelBenchResult>,
) -> Result<()> {
    const N: usize = 2304;
    const K: usize = 5120;
    const MAX_ROWS: usize = 4096;
    const FORMATS: [(DsGgufType, DType); 7] = [
        (DsGgufType::IQ1_S, DType::IQ1_S),
        (DsGgufType::IQ1_M, DType::IQ1_M),
        (DsGgufType::IQ2_XXS, DType::IQ2_XXS),
        (DsGgufType::Q4_K, DType::Q4_K),
        (DsGgufType::Q5_K, DType::Q5_K),
        (DsGgufType::Q6_K, DType::Q6_K),
        (DsGgufType::Q8_0, DType::Q8_0),
    ];
    let mut staging = DeviceBuf::alloc(MAX_ROWS * K + MAX_ROWS + N * (K + 1 + 2 * MAX_ROWS))?;
    stream.sync()?;
    for (format, dtype) in FORMATS {
        let bytes = dtype.tensor_byte_len(N * K)?;
        let weights = DeviceBuf::from_slice(&vec![0x22u8; bytes], stream)?;
        stream.sync()?;
        for rows in [16, 32, 64, 256, 1024, MAX_ROWS] {
            ensure!(
                Instant::now() < deadline,
                "SM86 GGUF prefill benchmark deadline exceeded"
            );
            let input = DeviceBuf::from_slice(&vec![bf16::ONE.to_bits(); rows * K], stream)?;
            let mut output = DeviceBuf::alloc(rows * N)?;
            results.push(measure_gpu_work(
                format!("gguf_{format:?}_prefill_m{rows}"),
                "GPU 0 device weights (warm)",
                bytes,
                stream,
                || {
                    ds_cuda::gguf_gemm_bf16_prefill(
                        format,
                        &input,
                        &weights,
                        &mut output,
                        &mut staging,
                        rows,
                        N,
                        K,
                        stream,
                    )
                },
            )?);
            if rows == 1024 {
                let mut slices = [std::ptr::null(); 8];
                slices[0] = weights.as_ptr();
                results.push(measure_gpu_work(
                    format!("gguf_{format:?}_q8_mma_m{rows}"),
                    "GPU 0 device weights (warm)",
                    bytes,
                    stream,
                    || {
                        // SAFETY: The existing prefill workspace fits all activation blocks.
                        let status = unsafe {
                            ffi::ds_gguf_q8_matmul(
                                gguf_format_code(format),
                                input.as_ptr(),
                                ffi::DsGgufSlicePtrs { slices },
                                output.as_mut_ptr(),
                                staging.as_mut_ptr(),
                                staging.len(),
                                count_i32(rows),
                                count_i32(N),
                                count_i32(K),
                                1,
                                1,
                                stream.raw(),
                            )
                        };
                        check_cuda(status, "q8_1 INT8 MMA prefill")
                    },
                )?);
            }
        }
    }
    Ok(())
}

fn bench_pcie_transfers(
    rig: &RigCluster,
    deadline: Instant,
    results: &mut Vec<KernelBenchResult>,
) -> Result<()> {
    const TRANSFER_BYTES: usize = 64 * 1024 * 1024;
    let host_input = PinnedHostBuf::<u8>::alloc(TRANSFER_BYTES)?;
    let mut host_output = PinnedHostBuf::<u8>::alloc(TRANSFER_BYTES)?;
    let mut devices = Vec::with_capacity(hw::NUM_GPUS);
    for gpu in 0..hw::NUM_GPUS {
        ensure!(
            Instant::now() < deadline,
            "pinned transfer benchmark deadline exceeded"
        );
        rig.set_device(gpu)?;
        let stream = rig.create_stream()?;
        let mut buffer = DeviceBuf::<u8>::alloc(TRANSFER_BYTES)?;
        results.push(measure_gpu_work(
            format!("pinned_h2d_gpu{gpu}"),
            "PCIe Gen4 pinned host",
            TRANSFER_BYTES,
            &stream,
            || buffer.copy_from_host(host_input.as_slice(), &stream),
        )?);
        results.push(measure_gpu_work(
            format!("pinned_d2h_gpu{gpu}"),
            "PCIe Gen4 pinned host",
            TRANSFER_BYTES,
            &stream,
            || {
                // SAFETY: The pinned destination and device source span TRANSFER_BYTES.
                // The stream owns GPU work on this buffer until synchronization.
                let status = unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        host_output.as_mut_ptr().cast(),
                        buffer.as_ptr().cast(),
                        TRANSFER_BYTES,
                        stream.raw(),
                    )
                };
                check_cuda(status, "pinned host D2H benchmark")
            },
        )?);
        devices.push((stream, buffer));
    }

    for dst in 0..devices.len() {
        rig.set_device(dst)?;
        let (before_dst, dst_and_after) = devices.split_at_mut(dst);
        let Some(((stream, dest), after_dst)) = dst_and_after.split_first_mut() else {
            unreachable!("dst is an index into devices");
        };
        let sources = before_dst
            .iter()
            .enumerate()
            .chain((dst + 1..).zip(after_dst.iter()));
        for (src, (_, source)) in sources {
            ensure!(
                Instant::now() < deadline,
                "peer transfer benchmark deadline exceeded"
            );
            ensure!(
                rig.peer_access_enabled(dst, src),
                "PCIe peer access unavailable from GPU {dst} to GPU {src}"
            );
            results.push(measure_gpu_work(
                format!("p2p_gpu{src}_to_gpu{dst}"),
                "PCIe Gen4 peer-to-peer",
                TRANSFER_BYTES,
                stream,
                || {
                    // SAFETY: The source and destination are on separate GPUs with peer
                    // access enabled. Their owning streams finish all work before reuse.
                    unsafe {
                        rig.memcpy_peer_async(
                            dest.as_mut_ptr().cast(),
                            dst,
                            source.as_ptr().cast(),
                            src,
                            TRANSFER_BYTES,
                            stream,
                        )
                    }
                },
            )?);
        }
    }
    Ok(())
}

fn measure_gpu_work(
    name: String,
    tier: &'static str,
    bytes: usize,
    stream: &CudaStream,
    mut enqueue: impl FnMut() -> Result<()>,
) -> Result<KernelBenchResult> {
    const ITERS: usize = 32;
    enqueue()?;
    stream.sync()?;

    let start = Instant::now();
    let launched = (0..ITERS).try_for_each(|_| enqueue());
    let synced = stream.sync();
    launched.and(synced)?;
    let avg = start.elapsed().max(Duration::from_nanos(1)).as_secs_f64() / count_f64(ITERS);
    Ok(KernelBenchResult {
        name,
        tier,
        iters: ITERS,
        avg_us: avg * 1e6,
        effective_gb_s: count_f64(bytes) / avg / 1e9,
    })
}
