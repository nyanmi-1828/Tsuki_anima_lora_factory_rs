//! Pure Rust PNG/JPEG/WebP decoding, aspect-preserving Lanczos3 resize, center crop, and normalization.

use std::path::Path;

use image::imageops::FilterType;
use image::RgbImage;

use crate::bf16::Bf16;

/// Pick `(width, height)` divisible by `step` closest to image aspect ratio and `target_area`,
/// matching `tsuki_anima/precompute.py::_pick_bucket_reso`.
pub fn pick_bucket_reso(
    orig_w: u32,
    orig_h: u32,
    target_area: u64,
    min_reso: u32,
    max_reso: u32,
    step: u32,
) -> (u32, u32) {
    let aspect = (orig_w as f64) / ((orig_h.max(1)) as f64);
    let ideal_h = ((target_area as f64) / aspect.max(1e-6)).sqrt();
    let ideal_w = ideal_h * aspect;

    let step_f = step.max(1) as f64;
    let round_step = |val: f64| -> u32 {
        let rounded = (val / step_f).round() as i64 * (step.max(1) as i64);
        let clamped = rounded.max(min_reso as i64).min(max_reso as i64);
        clamped as u32
    };

    (round_step(ideal_w), round_step(ideal_h))
}

/// Convert an `RgbImage` to aspect-preserving Lanczos3-resized, center-cropped,
/// `[-1, 1]`-normalized NHWC `[bucket_h, bucket_w, 3]` `Bf16` buffer.
pub fn preprocess_rgb_image(rgb: &RgbImage, bucket_w: u32, bucket_h: u32) -> Vec<Bf16> {
    let (ow, oh) = (rgb.width(), rgb.height());
    let scale = ((bucket_w as f64) / (ow.max(1) as f64))
        .max((bucket_h as f64) / (oh.max(1) as f64));
    let rw = ((ow as f64) * scale).round().max(bucket_w as f64) as u32;
    let rh = ((oh as f64) * scale).round().max(bucket_h as f64) as u32;

    let resized_owned;
    let src_img: &RgbImage = if (rw, rh) != (ow, oh) {
        resized_owned = image::imageops::resize(rgb, rw, rh, FilterType::Lanczos3);
        &resized_owned
    } else {
        rgb
    };

    let left = rw.saturating_sub(bucket_w) / 2;
    let top = rh.saturating_sub(bucket_h) / 2;

    let mut out = Vec::with_capacity((bucket_w as usize) * (bucket_h as usize) * 3);
    for y in 0..bucket_h {
        for x in 0..bucket_w {
            let p = src_img.get_pixel(left + x, top + y);
            out.push(Bf16::from_f32((p[0] as f32) / 127.5 - 1.0));
            out.push(Bf16::from_f32((p[1] as f32) / 127.5 - 1.0));
            out.push(Bf16::from_f32((p[2] as f32) / 127.5 - 1.0));
        }
    }
    out
}

pub fn load_and_preprocess_image(
    path: impl AsRef<Path>,
    bucket_w: u32,
    bucket_h: u32,
) -> Result<(Vec<Bf16>, u32, u32), String> {
    let path_ref = path.as_ref();
    let dyn_img = image::open(path_ref)
        .map_err(|e| format!("Failed decoding image {:?}: {e}", path_ref))?;
    let rgb = dyn_img.to_rgb8();
    let (ow, oh) = (rgb.width(), rgb.height());
    let buf = preprocess_rgb_image(&rgb, bucket_w, bucket_h);
    Ok((buf, ow, oh))
}

pub fn probe_image_dimensions(path: impl AsRef<Path>) -> Result<(u32, u32), String> {
    let path_ref = path.as_ref();
    image::image_dimensions(path_ref)
        .map_err(|e| format!("Failed reading image dimensions {:?}: {e}", path_ref))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pick_bucket_reso() {
        let target = 896u64 * 1152u64;
        assert_eq!(pick_bucket_reso(896, 1152, target, 512, 1536, 64), (896, 1152));
        assert_eq!(pick_bucket_reso(1024, 1024, target, 512, 1536, 64), (1024, 1024));
        assert_eq!(pick_bucket_reso(2048, 1024, target, 512, 1536, 64), (1408, 704));
        assert_eq!(pick_bucket_reso(100, 1000, target, 512, 1536, 64), (512, 1536));
    }

    #[test]
    fn test_preprocess_rgb_bounds() {
        let mut img = RgbImage::new(64, 64);
        img.put_pixel(0, 0, image::Rgb([0, 128, 255]));
        img.put_pixel(63, 63, image::Rgb([255, 0, 127]));
        let out = preprocess_rgb_image(&img, 64, 64);
        assert_eq!(out.len(), 64 * 64 * 3);
        assert!((out[0].to_f32() + 1.0).abs() < 1e-2);
        assert!((out[2].to_f32() - 1.0).abs() < 1e-2);
        for v in &out {
            let fv = v.to_f32();
            assert!(fv >= -1.01 && fv <= 1.01);
        }
    }
}
