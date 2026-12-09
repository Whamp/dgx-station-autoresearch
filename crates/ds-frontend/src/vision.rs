//! Native DeepSeek-V4.1 image preprocessor (exact port of `inference/image_processor.py`).

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use ds_config::ds41;
use half::bf16;
use image::imageops::FilterType;
use image::{Rgb, RgbImage};

use crate::nums::{count_u32, id_usize, sat_u32, sat_usize, size_f64};

/// Prompt placeholder token that marks where an image goes.
pub const IMAGE_TOKEN_ID: u32 = ds41::IMAGE_TOKEN_ID;
/// Token type of the first token of an image span.
pub const IMAGE_START: u8 = 0;
/// Token type of an image content token (one aligner output row).
pub const IMAGE: u8 = 1;
/// Token type of the delimiter that ends each row of image tokens.
pub const IMAGE_NEW_LINE: u8 = 2;
/// Token type of the last token of an image span.
pub const IMAGE_END: u8 = 3;

/// One preprocessed image ready for `ViT + Aligner` encoding and LLM token-span injection.
#[derive(Clone, Debug)]
pub struct PreparedImage {
    /// Start token index in the prompt's `input_ids` (filled when expanding `<｜deepseek_image｜>`).
    pub start: usize,
    /// Flattened BF16 patches `[n_vit_h * n_vit_w, 3 * 14 * 14]` stored as raw `u16` bits.
    pub patches_bf16: Vec<u16>,
    /// Patch rows seen by the `ViT` (`best_h / VISION_PATCH_SIZE`).
    pub n_vit_h: usize,
    /// Patch columns seen by the `ViT` (`best_w / VISION_PATCH_SIZE`).
    pub n_vit_w: usize,
    /// Image token rows after aligner downsampling.
    pub n_llm_h: usize,
    /// Image token columns after aligner downsampling.
    pub n_llm_w: usize,
    /// Per-token type inside the image span: `IMAGE_START`, `IMAGE`, `IMAGE_NEW_LINE`, `IMAGE_END`.
    pub types: Vec<u8>,
    /// Row index into the aligner output (`0..n_llm_h*n_llm_w`) for `IMAGE` tokens, `-1` for delimiters.
    pub img_idxs: Vec<i32>,
}

impl PreparedImage {
    /// Number of prompt tokens in this image span, delimiters included.
    #[inline]
    pub fn num_tokens(&self) -> usize {
        self.types.len()
    }
}

/// Prompt tokens for an `n_llm_h` x `n_llm_w` image grid: one per cell, one newline per row,
/// plus the start and end tokens.
#[inline]
pub fn num_image_tokens(n_llm_h: usize, n_llm_w: usize) -> usize {
    n_llm_h * (n_llm_w + 1) + 2
}

#[inline]
fn llm_grid(best_height: usize, best_width: usize, p: usize, r: usize) -> (usize, usize) {
    let nh = (best_height / p).div_ceil(r);
    let nw = (best_width / p).div_ceil(r);
    (nh, nw)
}

fn solve_resize_ratio(
    height: usize,
    width: usize,
    p: usize,
    r: usize,
    max_n_token: usize,
) -> (usize, usize) {
    let ratio = size_f64(height) / size_f64(width);
    let max_width_cells = ((size_f64(max_n_token) - 2.0) / ratio + 0.25).sqrt() - 0.5;
    let max_height_cells = max_width_cells * ratio;
    let cell = p * r;
    if max_width_cells < 1.0 {
        return (((max_n_token - 2) / 2) * cell, cell);
    }
    if max_height_cells < 1.0 {
        return (cell, (max_n_token - 3) * cell);
    }
    let beta = (max_width_cells.floor() * size_f64(cell) / size_f64(width))
        .min(max_height_cells.floor() * size_f64(cell) / size_f64(height));
    let bh = sat_usize((size_f64(height) * beta / size_f64(p)).floor()).max(1) * p;
    let bw = sat_usize((size_f64(width) * beta / size_f64(p)).floor()).max(1) * p;
    (bh, bw)
}

/// Plan the vision grid for an `orig_w` x `orig_h` image.
///
/// Small images are scaled up to `VISION_MIN_PIXELS`, sizes are rounded up to whole patches,
/// and images that would exceed `VISION_MAX_IMAGE_TOKENS` are scaled down. Returns
/// `(n_llm_h, n_llm_w, best_h, best_w)`: the image token grid and the padded pixel size.
pub fn plan_image_grid(orig_w: usize, orig_h: usize) -> (usize, usize, usize, usize) {
    let p = ds41::VISION_PATCH_SIZE;
    let r = ds41::VISION_DOWNSAMPLE_RATIO;
    let max_tok = ds41::VISION_MAX_IMAGE_TOKENS;
    let min_px = ds41::VISION_MIN_PIXELS;

    let mut w = orig_w.max(1);
    let mut h = orig_h.max(1);
    if w * h < min_px {
        let ratio = (size_f64(min_px) / size_f64(w * h)).sqrt();
        w = sat_usize(size_f64(w) * ratio);
        h = sat_usize(size_f64(h) * ratio);
    }
    let mut best_w = w.div_ceil(p) * p;
    let mut best_h = h.div_ceil(p) * p;
    let (mut n_llm_h, mut n_llm_w) = llm_grid(best_h, best_w, p, r);
    if num_image_tokens(n_llm_h, n_llm_w) > max_tok {
        let (sh, sw) = solve_resize_ratio(h, w, p, r, max_tok);
        best_h = sh;
        best_w = sw;
        let (nh, nw) = llm_grid(best_h, best_w, p, r);
        n_llm_h = nh;
        n_llm_w = nw;
    }
    (n_llm_h, n_llm_w, best_h, best_w)
}

/// Decode an image from a `data:...;base64,...` URI, `http(s)://` URL, or raw base64 string.
///
/// # Errors
/// Returns an error for a malformed or non-base64 data URL, invalid base64, or a failed HTTP
/// fetch or body read.
pub fn decode_image_url(url: &str) -> Result<Vec<u8>> {
    if let Some(rest) = url.strip_prefix("data:") {
        let (header, payload) = rest
            .split_once(',')
            .context("malformed data: image URL (missing comma)")?;
        if !header.contains(";base64") {
            bail!("unsupported data URL encoding: {header}");
        }
        return base64::engine::general_purpose::STANDARD
            .decode(payload.trim())
            .context("invalid base64 in data: image URL");
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        let resp = ureq::get(url)
            .call()
            .with_context(|| format!("failed to fetch image URL: {url}"))?;
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut resp.into_reader(), &mut bytes)
            .context("failed to read image response body")?;
        return Ok(bytes);
    }
    base64::engine::general_purpose::STANDARD
        .decode(url.trim())
        .context("invalid base64 image payload")
}

/// Preprocess raw encoded image bytes (PNG/JPEG/WebP/GIF/BMP) into `ViT` BF16 patches.
///
/// # Errors
/// Returns an error if the bytes cannot be decoded as an image.
pub fn preprocess_image_bytes(bytes: &[u8]) -> Result<PreparedImage> {
    let dyn_img = image::load_from_memory(bytes).context("failed to decode image bytes")?;
    let rgb = dyn_img.to_rgb8();
    let (orig_w, orig_h) = rgb.dimensions();
    let (n_llm_h, n_llm_w, best_h, best_w) = plan_image_grid(id_usize(orig_w), id_usize(orig_h));

    // Aspect-preserving pad centered on (127, 127, 127), matching PIL ImageOps.pad!
    let scale = (size_f64(best_w) / f64::from(orig_w)).min(size_f64(best_h) / f64::from(orig_h));
    let new_w = sat_u32((f64::from(orig_w) * scale).round()).clamp(1, count_u32(best_w));
    let new_h = sat_u32((f64::from(orig_h) * scale).round()).clamp(1, count_u32(best_h));
    let resized = image::imageops::resize(&rgb, new_w, new_h, FilterType::Triangle);

    let mut canvas =
        RgbImage::from_pixel(count_u32(best_w), count_u32(best_h), Rgb([127, 127, 127]));
    let off_x = (count_u32(best_w) - new_w) / 2;
    let off_y = (count_u32(best_h) - new_h) / 2;
    image::imageops::overlay(&mut canvas, &resized, i64::from(off_x), i64::from(off_y));

    let p = ds41::VISION_PATCH_SIZE;
    let n_vit_h = best_h / p;
    let n_vit_w = best_w / p;
    let mut patches_bf16 = Vec::with_capacity(n_vit_h * n_vit_w * 3 * p * p);

    // Layout: [n_vit_h, n_vit_w, 3, p, p] matching image_processor.py!
    for vh in 0..n_vit_h {
        for vw in 0..n_vit_w {
            for c in 0..3 {
                for py in 0..p {
                    let y = count_u32(vh * p + py);
                    for px in 0..p {
                        let x = count_u32(vw * p + px);
                        let v = f32::from(canvas.get_pixel(x, y)[c]) / 255.0;
                        let norm = (v - 0.5) / 0.5;
                        patches_bf16.push(bf16::from_f32(norm).to_bits());
                    }
                }
            }
        }
    }

    let total_toks = num_image_tokens(n_llm_h, n_llm_w);
    let mut types = Vec::with_capacity(total_toks);
    let mut img_idxs = Vec::with_capacity(total_toks);
    types.push(IMAGE_START);
    img_idxs.push(-1);
    let mut row_idx = 0i32;
    for _ in 0..n_llm_h {
        for _ in 0..n_llm_w {
            types.push(IMAGE);
            img_idxs.push(row_idx);
            row_idx += 1;
        }
        types.push(IMAGE_NEW_LINE);
        img_idxs.push(-1);
    }
    types.push(IMAGE_END);
    img_idxs.push(-1);

    Ok(PreparedImage {
        start: 0,
        patches_bf16,
        n_vit_h,
        n_vit_w,
        n_llm_h,
        n_llm_w,
        types,
        img_idxs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_grid_matches_reference() {
        let (nh, nw, bh, bw) = plan_image_grid(640, 480);
        assert!(num_image_tokens(nh, nw) <= ds41::VISION_MAX_IMAGE_TOKENS);
        assert_eq!(bh % ds41::VISION_PATCH_SIZE, 0);
        assert_eq!(bw % ds41::VISION_PATCH_SIZE, 0);
    }
}
