//! GPU checks that the attention-state writers round exactly as DeepSeek-V4.1's reference
//! `inference/kernel.py` does, and that packed FP4 rows decode to the same values everywhere
//! they are read. The CPU model below follows kernel.py's definitions with table searches,
//! independent of the CUDA helpers' arithmetic.

use super::*;
use half::bf16;

const E2M1_MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Nearest entry of an ascending table of codes' magnitudes; a tie picks the even code, which is
/// the one with a zero mantissa bit (round to nearest even).
fn nearest_even_code(table: &[f32], magnitude: f32) -> f32 {
    let mut best = 0;
    for (code, &value) in table.iter().enumerate() {
        let distance = (value - magnitude).abs();
        let best_distance = (table[best] - magnitude).abs();
        match distance.total_cmp(&best_distance) {
            std::cmp::Ordering::Less => best = code,
            std::cmp::Ordering::Equal if code % 2 == 0 => best = code,
            _ => {}
        }
    }
    table[best]
}

fn e2m1(value: f32) -> f32 {
    nearest_even_code(&E2M1_MAGNITUDES, value.abs().min(6.0)).copysign(value)
}

/// Every non-negative finite E4M3 (fn) value in code order 0x00..=0x7E.
fn e4m3_table() -> Vec<f32> {
    (0_u8..0x7f)
        .map(|bits| {
            let exponent = i32::from(bits >> 3);
            let mantissa = f32::from(bits & 7);
            if exponent == 0 {
                mantissa * 2_f32.powi(-9)
            } else {
                (1.0 + mantissa / 8.0) * 2_f32.powi(exponent - 7)
            }
        })
        .collect()
}

fn e4m3(value: f32, table: &[f32]) -> f32 {
    nearest_even_code(table, value.abs().min(448.0)).copysign(value)
}

/// `fast_round_scale` in kernel.py: the smallest power of two at or above a positive `t`.
fn pow2_ceil(t: f32) -> f32 {
    let mut scale = 1.0_f32;
    while scale < t {
        scale *= 2.0;
    }
    while scale * 0.5 >= t {
        scale *= 0.5;
    }
    scale
}

fn group_absmax(group: &[f32]) -> f32 {
    group.iter().fold(0.0_f32, |max, value| max.max(value.abs()))
}

/// Compressed KV rows: `fp4_act_quant(x, 16, scale_dtype=float8_e4m3fn)`.
fn reference_compressed_kv(values: &[f32], table: &[f32]) -> Vec<f32> {
    values
        .chunks(16)
        .flat_map(|group| {
            let amax = group_absmax(group).max(6.0 * 2_f32.powi(-9));
            let scale = e4m3(amax / 6.0, table);
            group.iter().map(move |&x| e2m1((x / scale).clamp(-6.0, 6.0)) * scale)
        })
        .collect()
}

/// Index keys and queries: `fp4_act_quant(x, 32)` with E8M0 scales.
fn reference_index(values: &[f32]) -> Vec<f32> {
    values
        .chunks(32)
        .flat_map(|group| {
            let amax = group_absmax(group).max(6.0 * 2_f32.powi(-126));
            let scale = pow2_ceil(amax * (1.0 / 6.0));
            group.iter().map(move |&x| e2m1((x / scale).clamp(-6.0, 6.0)) * scale)
        })
        .collect()
}

/// Sliding-window KV: `act_quant(x, 32, scale_fmt="ue8m0")`.
fn reference_window(values: &[f32], table: &[f32]) -> Vec<f32> {
    values
        .chunks(32)
        .flat_map(|group| {
            let amax = group_absmax(group).max(1e-4);
            let scale = pow2_ceil(amax * (1.0 / 448.0));
            group.iter().map(move |&x| e4m3((x / scale).clamp(-448.0, 448.0), table) * scale)
        })
        .collect()
}

fn floats(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|&b| bf16::from_bits(b).to_f32()).collect()
}

/// Deterministic BF16 values spread over several binades, so many fall on rounding ties.
fn pseudo_random_bf16(count: usize, seed: u32) -> Vec<u16> {
    let mut state = seed;
    (0..count)
        .map(|index| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let mantissa = f32::from(u16::try_from(state >> 24).unwrap_or(0)) / 256.0;
            let binade = i32::try_from((state >> 8) % 7).unwrap_or(0) - 3;
            let sign = if index % 3 == 0 { -1.0 } else { 1.0 };
            bf16::from_f32(sign * (1.0 + mantissa) * 2_f32.powi(binade)).to_bits()
        })
        .collect()
}

/// One 32-value group with amax 6 (power-of-two scale 1 and E4M3 scale 1) holding exact
/// E2M1 ties in both signs.
fn fp4_tie_group() -> [f32; 32] {
    let ties = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0];
    std::array::from_fn(|i| if i % 2 == 0 { ties[(i / 2) % 8] } else { -ties[(i / 2) % 8] })
}

/// The rounding is exact, so the oracle is bit equality (signed zeros included).
fn assert_matches(label: &str, got: &[f32], expected: &[f32]) {
    assert_eq!(got.len(), expected.len());
    for (index, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert_eq!(g.to_bits(), e.to_bits(), "{label}[{index}]: got {g}, reference {e}");
    }
}

/// How many values the rounding changed; guards against a fixture the rounding ignores.
fn changed(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

#[test]
fn indexer_query_rounding_matches_reference_fp4() -> Result<()> {
    const HEADS: usize = 32;
    const DIM: usize = 128;
    let rig = RigCluster::init()?;
    let stream = rig.create_stream()?;
    let mut input = pseudo_random_bf16(HEADS * DIM, 7);
    for (slot, &value) in input[..32].iter_mut().zip(&fp4_tie_group()) {
        *slot = bf16::from_f32(value).to_bits();
    }
    input[32..64].fill(0); // an all-zero group keeps its floored scale
    for (index, slot) in input[64..96].iter_mut().enumerate() {
        *slot = bf16::from_f32(1.0e-30 * (1.0 + f32::from(u8::try_from(index).unwrap_or(0)))).to_bits();
    }
    for (index, slot) in input[96..128].iter_mut().enumerate() {
        *slot = bf16::from_f32(-3.0e4 + 1000.0 * f32::from(u8::try_from(index).unwrap_or(0))).to_bits();
    }
    let mut q = DeviceBuf::from_slice(&input, &stream)?;
    check_cuda(
        // SAFETY: `q` holds one token of 32 heads by 128 BF16 values on the stream's GPU.
        unsafe { ffi::ds_indexer_round_queries_fp4_bf16(q.as_mut_ptr(), 1, 32, 128, stream.raw()) },
        "round indexer queries",
    )?;
    let mut got = vec![0_u16; HEADS * DIM];
    q.copy_to_host(&mut got, &stream)?;
    let before = floats(&input);
    let expected = reference_index(&before);
    assert!(changed(&expected, &before) > 1000);
    assert_matches("index query", &floats(&got), &expected);
    Ok(())
}

#[test]
fn kv_writers_round_window_and_compressed_rows_like_the_reference() -> Result<()> {
    const HEAD: usize = 512;
    const INDEX: usize = 128;
    const ROPE: usize = 64;
    const TOKENS: usize = 2;
    let table = e4m3_table();
    let rig = RigCluster::init()?;
    let stream = rig.create_stream()?;
    let norm = DeviceBuf::from_slice(&pseudo_random_bf16(HEAD, 3), &stream)?;
    let index_norm = DeviceBuf::from_slice(&pseudo_random_bf16(INDEX, 5), &stream)?;
    let cos_sin: Vec<f32> = (0..TOKENS * ROPE)
        .map(|i| if i % 2 == 0 { 0.6 } else { 0.8 })
        .collect();
    let cos_sin = DeviceBuf::from_slice(&cos_sin, &stream)?;
    let positions = DeviceBuf::from_slice(&[0_i32, 1], &stream)?;
    let slots = DeviceBuf::from_slice(&[0_i32, 0], &stream)?;
    let kv_in = DeviceBuf::from_slice(&pseudo_random_bf16(TOKENS * HEAD, 11), &stream)?;
    let mut latent = pseudo_random_bf16(TOKENS * HEAD, 13);
    // Group 0 of each row: amax 6 gives an E4M3 scale of 1, so the ties stay exact ties.
    for row in 0..TOKENS {
        for (slot, &value) in latent[row * HEAD..row * HEAD + 16].iter_mut().zip(&fp4_tie_group()) {
            *slot = bf16::from_f32(value).to_bits();
        }
    }
    let latent = DeviceBuf::from_slice(&latent, &stream)?;
    let raw_keys: Vec<f32> = floats(&pseudo_random_bf16(TOKENS * INDEX, 17));
    let raw_keys = DeviceBuf::from_slice(&raw_keys, &stream)?;

    let mut outputs = Vec::new();
    for round in [0, 1] {
        let mut current = DeviceBuf::<u16>::alloc(TOKENS * HEAD)?;
        let mut window_head = DeviceBuf::<u16>::alloc(HEAD)?;
        let mut keys = DeviceBuf::<u16>::alloc(TOKENS * INDEX)?;
        let mut compressed = DeviceBuf::<u16>::alloc(TOKENS * HEAD)?;
        check_cuda(
            // SAFETY: Every buffer holds the two 512-wide rows (or one row for `window_head`) the
            // kernel reads or writes, and `cos_sin` covers positions 0 and 1.
            unsafe {
                ffi::ds_kv_norm_rope_write_strided_bf16(
                    kv_in.as_ptr(), 512, norm.as_ptr(), cos_sin.as_ptr(), positions.as_ptr(),
                    current.as_mut_ptr(), window_head.as_mut_ptr(), 2, 512, 64, 1e-6, round,
                    stream.raw(),
                )
            },
            "window KV writer",
        )?;
        check_cuda(
            // SAFETY: Ratio 1 appends both tokens to slot 0, whose caches hold two rows each;
            // the inputs hold two rows of 128 keys and 512 latent values.
            unsafe {
                ffi::ds_indexer_append_k_and_rope_latent_bf16(
                    raw_keys.as_ptr(), index_norm.as_ptr(), latent.as_ptr(), cos_sin.as_ptr(),
                    positions.as_ptr(), slots.as_ptr(), keys.as_mut_ptr(), compressed.as_mut_ptr(),
                    2, 2, 1, 512, 128, 64, 1e-6, round, stream.raw(),
                )
            },
            "compressed KV and index key writer",
        )?;
        let mut host = [vec![0_u16; TOKENS * HEAD], vec![0; HEAD], vec![0; TOKENS * INDEX], vec![0; TOKENS * HEAD]];
        current.copy_to_host(&mut host[0], &stream)?;
        window_head.copy_to_host(&mut host[1], &stream)?;
        keys.copy_to_host(&mut host[2], &stream)?;
        compressed.copy_to_host(&mut host[3], &stream)?;
        outputs.push(host.map(|bits| floats(&bits)));
    }
    let [plain, rounded] = [&outputs[0], &outputs[1]];
    let window = reference_window(&plain[0], &table);
    assert!(changed(&window, &plain[0]) > 100);
    assert_matches("window", &rounded[0], &window);
    assert_matches("window first row", &rounded[1], &window[..HEAD]);
    assert_matches("index keys", &rounded[2], &reference_index(&plain[2]));
    let compressed = reference_compressed_kv(&plain[3], &table);
    assert!(changed(&compressed, &plain[3]) > 500);
    assert_matches("compressed KV", &rounded[3], &compressed);
    Ok(())
}

const PACKED_KV_BYTES: usize = 288;
const PACKED_INDEX_BYTES: usize = 68;

fn e2m1_code_value(nibble: u8) -> f32 {
    let magnitude = E2M1_MAGNITUDES[usize::from(nibble & 7)];
    if nibble & 8 == 0 { magnitude } else { -magnitude }
}

/// Decodes packed rows: `codes` bytes of two E2M1 values each (low nibble first), then one
/// scale byte per `group` values. The products are exact in BF16.
fn decode_packed(bytes: &[u8], values: usize, group: usize, scale: impl Fn(u8) -> f32) -> Vec<u16> {
    let row_bytes = values / 2 + values / group;
    bytes
        .chunks(row_bytes)
        .flat_map(|row| {
            let (codes, scales) = row.split_at(values / 2);
            let scale = &scale;
            (0..values).map(move |i| {
                let code = codes[i / 2] >> (4 * (i % 2));
                bf16::from_f32(e2m1_code_value(code & 15) * scale(scales[i / group])).to_bits()
            })
        })
        .collect()
}

fn decode_packed_kv(bytes: &[u8], table: &[f32]) -> Vec<u16> {
    decode_packed(bytes, 512, 16, |b| {
        let magnitude = table[usize::from(b & 0x7f)];
        if b & 0x80 == 0 { magnitude } else { -magnitude }
    })
}

fn decode_packed_index(bytes: &[u8]) -> Vec<u16> {
    decode_packed(bytes, 128, 32, |b| f32::from_bits(u32::from(b) << 23))
}

fn as_bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn as_words(bytes: &[u8]) -> Vec<u16> {
    bytes.chunks(2).map(|pair| u16::from_le_bytes([pair[0], pair[1]])).collect()
}

/// Deterministic bytes; `scale_range` bounds every row's trailing scale bytes.
fn packed_rows(rows: usize, row_bytes: usize, codes: usize, scale_range: (u8, u8), seed: u32) -> Vec<u8> {
    let mut state = seed;
    let mut next = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        u8::try_from(state >> 24).unwrap_or(0)
    };
    (0..rows * row_bytes)
        .map(|i| {
            let byte = next();
            if i % row_bytes < codes {
                byte
            } else {
                scale_range.0 + byte % (scale_range.1 - scale_range.0)
            }
        })
        .collect()
}

/// BF16 values in [-1, 1).
fn unit_bf16(count: usize, seed: u32) -> Vec<u16> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let unit = f32::from(u16::try_from(state >> 16).unwrap_or(0)) / 32768.0 - 1.0;
            bf16::from_f32(unit).to_bits()
        })
        .collect()
}

#[test]
fn packed_writer_rows_decode_to_the_rounded_rows() -> Result<()> {
    const TOKENS: usize = 2;
    let table = e4m3_table();
    let rig = RigCluster::init()?;
    let stream = rig.create_stream()?;
    let index_norm = DeviceBuf::from_slice(&pseudo_random_bf16(128, 5), &stream)?;
    let cos_sin: Vec<f32> = (0..TOKENS * 64).map(|i| if i % 2 == 0 { 0.6 } else { 0.8 }).collect();
    let cos_sin = DeviceBuf::from_slice(&cos_sin, &stream)?;
    let positions = DeviceBuf::from_slice(&[0_i32, 1], &stream)?;
    let slots = DeviceBuf::from_slice(&[0_i32, 0], &stream)?;
    let latent = DeviceBuf::from_slice(&pseudo_random_bf16(TOKENS * 512, 13), &stream)?;
    let raw_keys = DeviceBuf::from_slice(&floats(&pseudo_random_bf16(TOKENS * 128, 17)), &stream)?;
    let mut written = Vec::new();
    for (format, key_words, row_words) in [(1, 128, 512), (2, PACKED_INDEX_BYTES / 2, PACKED_KV_BYTES / 2)] {
        let mut keys = DeviceBuf::<u16>::alloc(TOKENS * key_words)?;
        let mut compressed = DeviceBuf::<u16>::alloc(TOKENS * row_words)?;
        check_cuda(
            // SAFETY: Ratio 1 appends both tokens to slot 0, whose caches hold two rows of this
            // format's width; the inputs hold two rows of 128 keys and 512 latent values.
            unsafe {
                ffi::ds_indexer_append_k_and_rope_latent_bf16(
                    raw_keys.as_ptr(), index_norm.as_ptr(), latent.as_ptr(), cos_sin.as_ptr(),
                    positions.as_ptr(), slots.as_ptr(), keys.as_mut_ptr(), compressed.as_mut_ptr(),
                    2, 2, 1, 512, 128, 64, 1e-6, format, stream.raw(),
                )
            },
            "compressed KV and index key writer",
        )?;
        let mut host = [vec![0_u16; TOKENS * key_words], vec![0; TOKENS * row_words]];
        keys.copy_to_host(&mut host[0], &stream)?;
        compressed.copy_to_host(&mut host[1], &stream)?;
        written.push(host);
    }
    let [rounded, packed] = [&written[0], &written[1]];
    assert_eq!(decode_packed_index(&as_bytes(&packed[0])), rounded[0], "index keys");
    assert_eq!(decode_packed_kv(&as_bytes(&packed[1]), &table), rounded[1], "compressed KV");

    // The decode-row gather expands packed rows to the same BF16 values on the GPU.
    let source = DeviceBuf::from_slice(&packed[1], &stream)?;
    let slot = DeviceBuf::from_slice(&[0_i32], &stream)?;
    let mut ids = vec![0_i32; 640];
    ids[128] = 129; // compressed row 1, then row 0
    ids[129] = 128;
    let ids = DeviceBuf::from_slice(&ids, &stream)?;
    let mut gathered = DeviceBuf::<u16>::alloc(512 * 512)?;
    let mut local = DeviceBuf::<i32>::alloc(640)?;
    check_cuda(
        // SAFETY: One decode row: 640 ids, a 512-row BF16 output and two packed source rows.
        unsafe {
            ffi::ds_gather_decode_compressed_rows(
                source.as_ptr(), slot.as_ptr(), ids.as_ptr(), gathered.as_mut_ptr(),
                local.as_mut_ptr(), 128, 2, 1, 1, stream.raw(),
            )
        },
        "gather packed rows",
    )?;
    let mut host = vec![0_u16; 512 * 512];
    gathered.copy_to_host(&mut host, &stream)?;
    assert_eq!(host[..512], rounded[1][512..], "gathered row 1");
    assert_eq!(host[512..1024], rounded[1][..512], "gathered row 0");
    Ok(())
}

#[test]
fn attention_reads_packed_rows_as_their_bf16_values() -> Result<()> {
    const SLOTS: usize = 2;
    const RING: usize = 128;
    const COMP: usize = 600;
    const TOPK: usize = RING + 512;
    let table = e4m3_table();
    let rig = RigCluster::init()?;
    let stream = rig.create_stream()?;
    let packed = packed_rows(SLOTS * COMP, PACKED_KV_BYTES, 256, (0x28, 0x40), 21);
    let packed_dev = DeviceBuf::from_slice(&as_words(&packed), &stream)?;
    let bf16_dev = DeviceBuf::from_slice(&decode_packed_kv(&packed, &table), &stream)?;
    let window = DeviceBuf::from_slice(&unit_bf16(SLOTS * RING * 512, 23), &stream)?;
    let cos_sin: Vec<f32> = (0_u16..64 * 64).map(|i| (f32::from(i) * 0.37).sin()).collect();
    let cos_sin = DeviceBuf::from_slice(&cos_sin, &stream)?;
    // m = 1 takes the split-KV kernel, 32 the one-warpgroup fused kernel, 64 the shared-head
    // fused kernel, and 8 heads the per-warp kernel that loads rows with __ldg.
    for (m, heads) in [(1, 64), (3, 16), (32, 64), (64, 64), (4, 8)] {
        let q = DeviceBuf::from_slice(&unit_bf16(m * heads * 512, 29), &stream)?;
        let sink = DeviceBuf::from_slice(&vec![0.25_f32; heads], &stream)?;
        let slots: Vec<i32> = (0..m).map(|r| i32::try_from(r % SLOTS).unwrap_or(0)).collect();
        let positions: Vec<i32> = (0..m).map(|r| i32::try_from(r % 64).unwrap_or(0)).collect();
        let ids: Vec<i32> = (0..m * TOPK)
            .map(|i| {
                let (row, k) = (i / TOPK, i % TOPK);
                if k % 97 == 5 {
                    -1
                } else if k < RING {
                    i32::try_from(k).unwrap_or(0)
                } else {
                    i32::try_from(RING + (row * 37 + k * 13) % COMP).unwrap_or(0)
                }
            })
            .collect();
        let (slots, positions, ids) = (
            DeviceBuf::from_slice(&slots, &stream)?,
            DeviceBuf::from_slice(&positions, &stream)?,
            DeviceBuf::from_slice(&ids, &stream)?,
        );
        let mut outputs = Vec::new();
        for (rows, comp_packed) in [(&bf16_dev, 0), (&packed_dev, 1)] {
            let mut out = DeviceBuf::<u16>::alloc(m * heads * 512)?;
            check_cuda(
                // SAFETY: `q` and `out` hold `m` rows of `heads` 512-wide heads, the window
                // holds `RING` rows per slot, `rows` holds `COMP` rows per slot in the format
                // `comp_packed` names, and every id is -1, a window row or RING + a row below COMP.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_bf16(
                        q.as_ptr(), window.as_ptr(), rows.as_ptr(), slots.as_ptr(), sink.as_ptr(),
                        ids.as_ptr(), cos_sin.as_ptr(), positions.as_ptr(), out.as_mut_ptr(),
                        i32::try_from(m)?, i32::try_from(heads)?, 512, 64, i32::try_from(RING)?,
                        i32::try_from(COMP)?, comp_packed, i32::try_from(TOPK)?, 0.044_194_173,
                        stream.raw(),
                    )
                },
                "dual attention",
            )?;
            let mut host = vec![0_u16; m * heads * 512];
            out.copy_to_host(&mut host, &stream)?;
            outputs.push(host);
        }
        assert!(outputs[0].iter().any(|&bits| bits != 0), "m={m}: attention wrote nothing");
        assert_eq!(outputs[0], outputs[1], "m={m} heads={heads}");
    }
    Ok(())
}

#[test]
fn indexer_scores_packed_keys_as_their_bf16_values() -> Result<()> {
    const MAX_COMP: usize = 4096;
    const CAND_TOPK: usize = 128;
    const MAX_CAND: usize = MAX_COMP / 8;
    const ROW: usize = 128 + 512;
    let rig = RigCluster::init()?;
    let stream = rig.create_stream()?;
    let packed = packed_rows(2 * MAX_COMP, PACKED_INDEX_BYTES, 64, (118, 132), 31);
    let packed_dev = DeviceBuf::from_slice(&as_words(&packed), &stream)?;
    let bf16_dev = DeviceBuf::from_slice(&decode_packed_index(&packed), &stream)?;
    // One token takes the per-token kernels, 4 the query-tiled kernel (shared keys for one
    // slot, per-warp keys for two), 16 the 16-query tile. Mode 1 scores every key and picks
    // candidate blocks; mode 2 scores only those blocks.
    for (n, two_slots) in [(1, false), (4, false), (4, true), (16, true)] {
        let q = DeviceBuf::from_slice(&unit_bf16(n * 32 * 128, 37), &stream)?;
        let weights: Vec<f32> = floats(&unit_bf16(n * 32, 41));
        let weights = DeviceBuf::from_slice(&weights, &stream)?;
        let positions: Vec<i32> = (0..n).map(|t| i32::try_from(3000 + 7 * t).unwrap_or(0)).collect();
        let slots: Vec<i32> = (0..n).map(|t| i32::from(two_slots && t % 2 == 1)).collect();
        let (positions, slots) = (DeviceBuf::from_slice(&positions, &stream)?, DeviceBuf::from_slice(&slots, &stream)?);
        let mut results = Vec::new();
        for (keys, keys_packed) in [(&bf16_dev, 0), (&packed_dev, 1)] {
            let mut scores = DeviceBuf::<f32>::alloc(n * MAX_COMP)?;
            let mut block_scores = DeviceBuf::<f32>::alloc(n * MAX_CAND)?;
            let mut blocks = DeviceBuf::<i32>::alloc(n * CAND_TOPK)?;
            let mut chosen = Vec::new();
            for mode in [1, 2] {
                let mut ids = DeviceBuf::<i32>::alloc(n * ROW)?;
                check_cuda(
                    // SAFETY: Every buffer holds `n` rows of the width passed beside it, and
                    // `keys` holds MAX_COMP rows per slot for slots 0 and 1 in the format
                    // `keys_packed` names.
                    unsafe {
                        ffi::ds_indexer_score_topk_candidates_ring_strided_bf16(
                            q.as_ptr(), weights.as_ptr(), keys.as_ptr(), positions.as_ptr(),
                            slots.as_ptr(), scores.as_mut_ptr(), block_scores.as_mut_ptr(),
                            blocks.as_mut_ptr(), ids.as_mut_ptr(), i32::try_from(n)?, 128, 128, 512,
                            1, i32::try_from(MAX_COMP)?, i32::try_from(MAX_COMP)?,
                            i32::try_from(MAX_CAND)?, i32::try_from(MAX_CAND)?,
                            i32::try_from(CAND_TOPK)?, 8, mode, 32, 128, keys_packed, stream.raw(),
                        )
                    },
                    "indexer scoring",
                )?;
                let mut host = vec![0_i32; n * ROW];
                ids.copy_to_host(&mut host, &stream)?;
                chosen.push(host);
            }
            results.push(chosen);
        }
        assert!(results[0][0].iter().any(|&id| id > 128), "n={n}: no compressed rows chosen");
        assert_eq!(results[0], results[1], "n={n} two_slots={two_slots}");
    }
    Ok(())
}
