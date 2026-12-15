//! Pure-Rust `.safetensors` dataset/canary cache, SHA-256 hashing, sequential low-VRAM
//! precomputation (VAE -> Qwen3+T5+LLMAdapter), and resolution-aware DiT workspace caching.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::bf16::Bf16;
use crate::cuda_ffi::CudaDevice;
use crate::dit::{DiTTrainWorkspace, DiTWorkspace, GradCkptConfig, DIT_CTX_DIM, DIT_IN_CHANNELS};
use crate::image_io::{load_and_preprocess_image, pick_bucket_reso, probe_image_dimensions};
use crate::json::{parse_json, JsonValue};
use crate::llm_adapter::{
    normalize_qwen_ids, normalize_t5_ids, pad_or_truncate_context_bf16, LlmAdapter,
};
use crate::qwen3::Qwen3Encoder;
use crate::safetensors::{write_safetensors_atomic, DType, SafetensorsFile, WriteTensor};
use crate::timestep_sampler::SplitMix64;
use crate::tokenizer_qwen::QwenTokenizer;
use crate::tokenizer_t5::T5Tokenizer;
use crate::vae::WanVaeEncoder;

/// Exact 32 default canary prompts from `tsuki_anima/configs/default_canaries.json`.
pub const DEFAULT_CANARY_PROMPTS: [&str; 32] = [
    "1girl, solo, standing in sunlit classroom, school uniform, window light, soft cel shading, medium shot",
    "1boy, solo, dark coat, city street at night, neon reflections, rain puddles, dramatic rim lighting",
    "2girls, sitting at wooden cafe table, talking, warm afternoon light, coffee cups, shallow depth of field",
    "1girl, dynamic jumping pose, fluttering skirt, blue sky with cumulus clouds, wide angle, foreshortening",
    "close-up portrait, 1girl, detailed eyes, gentle smile, wind-blown hair, clean lineart, studio white background",
    "fantasy castle on cliffside, sunset sky, golden clouds, tiny birds in distance, painterly landscape, no humans",
    "1girl, full body, standing on cobblestone bridge, traditional kimono, cherry blossom petals falling, soft focus background",
    "1boy, swordsmanship stance, dojo interior, wooden floor reflections, dust motes in sunbeam, high contrast",
    "chibi style, 1girl, cute expression, oversized hoodie, pastel colors, simple flat background",
    "mecha hangar interior, huge armored robot silhouette, maintenance scaffolding, cool cyan and orange industrial lights",
    "1girl, side profile, looking up at starry night sky, crescent moon, rooftop fence, deep indigo palette",
    "3people, band rehearsal room, electric guitar, drums, energetic atmosphere, cluttered realistic background",
    "1girl, reading thick book in library, towering bookshelves, warm lamp glow, quiet mood, upper body",
    "aerial view, coastal town with red roofs, harbor boats, sparkling ocean waves, bright daylight",
    "1girl, winter coat and scarf, breath visible in cold air, snowy park bench, overcast soft diffused light",
    "1boy, close-up back view, walking away down train platform, golden hour sunset, lens flare, cinematic framing",
    "monochrome ink wash sketch, 1girl, expressive brushwork, flowing long hair, minimalist white space",
    "watercolor illustration, flower garden greenhouse, glass roof, lush greenery, delicate sunlight bokeh",
    "1girl, cybernetic visor, dark alley, hologram signs, sharp high-contrast specular highlights, Dutch angle",
    "still life, antique teacup, open sketchbook, fountain pen, dried flowers on linen cloth, soft morning window light",
    "1girl, running along beach shoreline, splashing water droplets, sunset reflection on wet sand, wide shot",
    "low angle shot, 1boy sitting on stone steps, confident gaze, urban overpass behind, crisp shadows",
    "high angle shot, 1girl lying on grass field, white sundress, surrounded by daisies, dappled tree shade",
    "1girl, wizard robe, glowing magic circle in hands, dark stone chamber, dramatic warm-cool color contrast",
    "1girl, solo, full body, standing, looking at viewer, casual streetwear, downtown sidewalk, overcast daylight",
    "1girl, solo, full body, standing, black hair, pleated skirt, cardigan, brick plaza, natural lighting",
    "1girl, solo, upper body, looking at viewer, gentle expression, dark hair, simple white blouse, soft studio light",
    "1boy, solo, full body, standing, casual jacket and jeans, urban crosswalk, afternoon shadows",
    "1girl, solo, cowboy shot, walking, looking at viewer, brown hair, trench coat, autumn tree-lined street",
    "1boy, solo, upper body, looking at viewer, short dark hair, plain hoodie, neutral indoor wall",
    "1girl, solo, full body, standing, navy blazer, school bag, suburban train station, clear morning sky",
    "1girl, solo, standing, looking at viewer, denim jacket, black pants, sunlit shopping arcade",
];

// ============================================================================
// FIPS 180-4 SHA-256 (zero external crate dependencies)
// ============================================================================

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    bit_len: u64,
    buf: [u8; 64],
    buf_len: usize,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            bit_len: 0,
            buf: [0u8; 64],
            buf_len: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let j = i * 4;
            w[i] = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    pub fn update(&mut self, data: &[u8]) {
        self.bit_len = self.bit_len.wrapping_add((data.len() as u64).wrapping_mul(8));
        let mut idx = 0usize;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            idx += take;
            if self.buf_len == 64 {
                Self::compress(&mut self.state, &self.buf);
                self.buf_len = 0;
            }
        }
        while idx + 64 <= data.len() {
            let block: &[u8; 64] = data[idx..idx + 64].try_into().expect("64B block");
            Self::compress(&mut self.state, block);
            idx += 64;
        }
        if idx < data.len() {
            let rem = data.len() - idx;
            self.buf[..rem].copy_from_slice(&data[idx..]);
            self.buf_len = rem;
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let total_bits = self.bit_len;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            Self::compress(&mut self.state, &self.buf);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        Self::compress(&mut self.state, &self.buf);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    pub fn finalize_hex(self) -> String {
        let digest = self.finalize();
        let mut s = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }
}

pub fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize_hex()
}

// ============================================================================
// Canary prompts, smooth latent, & cached `.safetensors` dataset format
// ============================================================================

pub fn load_canary_prompts(path: Option<&Path>) -> Result<(Vec<String>, String), String> {
    let prompts: Vec<String> = if let Some(src) = path {
        let raw = std::fs::read_to_string(src)
            .map_err(|e| format!("Failed reading canary prompts {}: {e}", src.display()))?;
        let is_json = src
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("json"))
            .unwrap_or(false);
        if is_json {
            let val = parse_json(&raw)?;
            let arr = match &val {
                JsonValue::Object(obj) => obj
                    .get("prompts")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| format!("Canary JSON missing 'prompts' array in {}", src.display()))?,
                JsonValue::Array(a) => a.as_slice(),
                _ => return Err(format!("Unsupported canary JSON format in {}", src.display())),
            };
            let mut parsed = Vec::with_capacity(arr.len());
            for (idx, v) in arr.iter().enumerate() {
                let s = v.as_str().ok_or_else(|| {
                    format!(
                        "Canary JSON contains non-string entry at index {idx} in {}",
                        src.display()
                    )
                })?;
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    parsed.push(trimmed.to_string());
                }
            }
            parsed
        } else {
            raw.lines()
                .map(|ln| ln.trim())
                .filter(|ln| !ln.is_empty() && !ln.starts_with('#'))
                .map(|ln| ln.to_string())
                .collect()
        }
    } else {
        DEFAULT_CANARY_PROMPTS.iter().map(|s| (*s).to_string()).collect()
    };

    if prompts.is_empty() {
        return Err("load_canary_prompts: zero non-empty prompts".to_string());
    }
    let joined = prompts.join("\n");
    let digest = sha256_hex(joined.as_bytes());
    Ok((prompts, digest))
}

/// Spatially smoothed low-frequency canary latent matching `precompute.py::generate_smooth_canary_latent`
/// (2 passes of zero-padded 3x3 average pool, normalized to `target_std`).
pub fn generate_smooth_canary_latent(
    channels: usize,
    t_frames: usize,
    h_lat: usize,
    w_lat: usize,
    seed: u64,
    target_std: f32,
) -> Vec<f32> {
    let total = channels * t_frames * h_lat * w_lat;
    if total == 0 {
        return Vec::new();
    }
    let mut rng = SplitMix64::new(seed);
    let mut cur = vec![0.0f32; total];
    for v in &mut cur {
        *v = rng.next_normal_f32();
    }
    let mut next = vec![0.0f32; total];
    let hw = h_lat * w_lat;
    for _pass in 0..2 {
        for plane in 0..(channels * t_frames) {
            let src = &cur[plane * hw..(plane + 1) * hw];
            let dst = &mut next[plane * hw..(plane + 1) * hw];
            for y in 0..h_lat {
                for x in 0..w_lat {
                    let mut sum = 0.0f32;
                    for dy in [-1isize, 0, 1] {
                        let yy = y as isize + dy;
                        if yy < 0 || yy >= h_lat as isize {
                            continue;
                        }
                        for dx in [-1isize, 0, 1] {
                            let xx = x as isize + dx;
                            if xx < 0 || xx >= w_lat as isize {
                                continue;
                            }
                            sum += src[(yy as usize) * w_lat + (xx as usize)];
                        }
                    }
                    dst[y * w_lat + x] = sum / 9.0;
                }
            }
        }
        std::mem::swap(&mut cur, &mut next);
    }

    let mean = cur.iter().map(|&v| v as f64).sum::<f64>() / (total as f64);
    let var = if total > 1 {
        cur.iter()
            .map(|&v| {
                let d = (v as f64) - mean;
                d * d
            })
            .sum::<f64>()
            / ((total - 1) as f64)
    } else {
        0.0
    };
    let std = var.sqrt().max(1e-6);
    let scale = (target_std as f64 / std) as f32;
    for v in &mut cur {
        *v *= scale;
    }
    cur
}

#[derive(Debug, Clone)]
pub struct CachedSample {
    pub stem: String,
    pub width: usize,
    pub height: usize,
    pub h_lat: usize,
    pub w_lat: usize,
    pub latent_f32: Vec<f32>,
    pub context_bf16: Vec<Bf16>,
    pub ctx_len: usize,
    pub prompt: String,
}

impl CachedSample {
    pub fn validate(&self) -> Result<(), String> {
        if self.h_lat < 2 || self.w_lat < 2 || (self.h_lat & 1) != 0 || (self.w_lat & 1) != 0 {
            return Err(format!(
                "CachedSample {:?}: invalid even latent dims {}x{}",
                self.stem, self.h_lat, self.w_lat
            ));
        }
        let exp_lat = DIT_IN_CHANNELS * self.h_lat * self.w_lat;
        if self.latent_f32.len() != exp_lat {
            return Err(format!(
                "CachedSample {:?}: latent len {} != {exp_lat}",
                self.stem,
                self.latent_f32.len()
            ));
        }
        if self.ctx_len == 0 || self.context_bf16.len() != self.ctx_len * DIT_CTX_DIM {
            return Err(format!(
                "CachedSample {:?}: context len {} != {}*{}",
                self.stem,
                self.context_bf16.len(),
                self.ctx_len,
                DIT_CTX_DIM
            ));
        }
        if self.latent_f32.iter().any(|v| !v.is_finite()) {
            return Err(format!("CachedSample {:?}: non-finite latent", self.stem));
        }
        if self.context_bf16.iter().any(|v| !v.to_f32().is_finite()) {
            return Err(format!("CachedSample {:?}: non-finite context", self.stem));
        }
        Ok(())
    }
}

pub fn save_cached_sample(path: &Path, sample: &CachedSample) -> Result<(), String> {
    sample.validate()?;
    let mut lat_bytes = Vec::with_capacity(sample.latent_f32.len() * 4);
    for &v in &sample.latent_f32 {
        lat_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut ctx_bytes = Vec::with_capacity(sample.context_bf16.len() * 2);
    for v in &sample.context_bf16 {
        ctx_bytes.extend_from_slice(&v.0.to_le_bytes());
    }
    let mut meta = BTreeMap::new();
    meta.insert("format".to_string(), "tsuki-anima-sample-v1".to_string());
    meta.insert("stem".to_string(), sample.stem.clone());
    meta.insert("width".to_string(), sample.width.to_string());
    meta.insert("height".to_string(), sample.height.to_string());
    if !sample.prompt.is_empty() {
        meta.insert("prompt".to_string(), sample.prompt.clone());
    }
    write_safetensors_atomic(
        path,
        &meta,
        &[
            WriteTensor {
                name: "latent",
                dtype: DType::F32,
                shape: &[1, DIT_IN_CHANNELS, 1, sample.h_lat, sample.w_lat],
                data: &lat_bytes,
            },
            WriteTensor {
                name: "context",
                dtype: DType::BF16,
                shape: &[sample.ctx_len, DIT_CTX_DIM],
                data: &ctx_bytes,
            },
        ],
    )
}

pub fn load_cached_sample(path: &Path) -> Result<CachedSample, String> {
    let st = SafetensorsFile::open(path)?;
    let lat_meta = st
        .tensor("latent")
        .ok_or_else(|| format!("Sample {} missing 'latent' tensor", path.display()))?;
    let (h_lat, w_lat) = match lat_meta.shape.as_slice() {
        [1, 16, 1, h, w] | [16, 1, h, w] | [16, h, w] => (*h, *w),
        other => {
            return Err(format!(
                "Sample {} unsupported latent shape {other:?}",
                path.display()
            ))
        }
    };
    let latent_f32 = st.read_as_f32("latent")?;

    let ctx_meta = st
        .tensor("context")
        .ok_or_else(|| format!("Sample {} missing 'context' tensor", path.display()))?;
    let ctx_len = match ctx_meta.shape.as_slice() {
        [seq, DIT_CTX_DIM] | [1, seq, DIT_CTX_DIM] => *seq,
        other => {
            return Err(format!(
                "Sample {} unsupported context shape {other:?}",
                path.display()
            ))
        }
    };
    let context_bf16 = if ctx_meta.dtype == DType::BF16 {
        st.read_as_bf16("context")?
    } else {
        st.read_as_f32("context")?
            .into_iter()
            .map(Bf16::from_f32)
            .collect()
    };

    let stem = st
        .metadata()
        .get("stem")
        .cloned()
        .unwrap_or_else(|| {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("sample")
                .to_string()
        });
    let width = st
        .metadata()
        .get("width")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(w_lat * 8);
    let height = st
        .metadata()
        .get("height")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(h_lat * 8);
    let prompt = st.metadata().get("prompt").cloned().unwrap_or_default();

    let sample = CachedSample {
        stem,
        width,
        height,
        h_lat,
        w_lat,
        latent_f32,
        context_bf16,
        ctx_len,
        prompt,
    };
    sample.validate()?;
    Ok(sample)
}

pub fn load_cached_samples_dir(dir: &Path, limit: Option<usize>) -> Result<Vec<CachedSample>, String> {
    if !dir.is_dir() {
        return Err(format!("Cache directory does not exist: {}", dir.display()));
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("Failed listing {}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|de| de.path()))
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|x| x.to_str())
                    .map(|x| x.eq_ignore_ascii_case("safetensors"))
                    .unwrap_or(false)
        })
        .collect();
    files.sort();
    if let Some(lim) = limit {
        if lim > 0 && files.len() > lim {
            let idx = select_strided(files.len(), lim);
            files = idx.into_iter().map(|i| files[i].clone()).collect();
        }
    }
    if files.is_empty() {
        return Err(format!(
            "No .safetensors cached samples found in {}",
            dir.display()
        ));
    }
    let mut out = Vec::with_capacity(files.len());
    for p in files {
        out.push(load_cached_sample(&p)?);
    }
    Ok(out)
}

pub fn select_strided(total: usize, max_count: usize) -> Vec<usize> {
    if total == 0 || max_count == 0 {
        return Vec::new();
    }
    if total <= max_count {
        return (0..total).collect();
    }
    if max_count == 1 {
        return vec![0];
    }
    let stride = (total as f64) / (max_count as f64);
    let mut out = Vec::with_capacity(max_count);
    for i in 0..max_count {
        let idx = (((i as f64) * stride).floor() as usize).min(total - 1);
        out.push(idx);
    }
    out
}

pub fn compute_canary_content_hash(samples: &[CachedSample], prompt_hash: Option<&str>) -> String {
    let mut h = Sha256::new();
    if let Some(ph) = prompt_hash {
        h.update(format!("prompt_hash:{ph}").as_bytes());
    }
    for (idx, s) in samples.iter().enumerate() {
        h.update(format!("batch:{idx}:stem:{}:{}x{}x{}", s.stem, s.h_lat, s.w_lat, s.ctx_len).as_bytes());
        for &v in &s.latent_f32 {
            h.update(&v.to_le_bytes());
        }
        for &v in &s.context_bf16 {
            h.update(&v.0.to_le_bytes());
        }
    }
    h.finalize_hex()[..24].to_string()
}

pub fn make_synthetic_samples(
    count: usize,
    h_lat: usize,
    w_lat: usize,
    ctx_len: usize,
    seed: u64,
    prefix: &str,
) -> Vec<CachedSample> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let s_seed = seed.wrapping_add((i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let latent_f32 = generate_smooth_canary_latent(DIT_IN_CHANNELS, 1, h_lat, w_lat, s_seed, 0.5);
        let mut rng = SplitMix64::new(s_seed ^ 0x517C_C1B7_2722_0A95);
        let mut context_bf16 = Vec::with_capacity(ctx_len * DIT_CTX_DIM);
        let scale = 1.0f32 / (DIT_CTX_DIM as f32).sqrt();
        for _ in 0..(ctx_len * DIT_CTX_DIM) {
            context_bf16.push(Bf16::from_f32(rng.next_normal_f32() * scale * 4.0));
        }
        out.push(CachedSample {
            stem: format!("{prefix}_{i:03}"),
            width: w_lat * 8,
            height: h_lat * 8,
            h_lat,
            w_lat,
            latent_f32,
            context_bf16,
            ctx_len,
            prompt: format!("{prefix} sample {i}"),
        });
    }
    out
}

// ============================================================================
// Sequential Low-VRAM Precomputation (`precompute` CLI)
// ============================================================================

#[derive(Debug, Clone)]
pub struct PrecomputeConfig {
    pub images_dir: PathBuf,
    pub out_dir: PathBuf,
    pub vae_path: PathBuf,
    pub qwen3_path: PathBuf,
    pub dit_path: PathBuf,
    pub qwen_tok_dir: PathBuf,
    pub t5_tok_path: PathBuf,
    pub canary_out_dir: Option<PathBuf>,
    pub canary_prompts_path: Option<PathBuf>,
    pub width: u32,
    pub height: u32,
    pub min_reso: u32,
    pub max_reso: u32,
    pub reso_step: u32,
    pub use_bucketing: bool,
    pub max_len: usize,
    pub pad_context: usize,
    pub device_id: i32,
    pub overwrite: bool,
}

#[derive(Debug, Clone)]
pub struct PrecomputeReport {
    pub num_dataset_samples: usize,
    pub num_canaries: usize,
    pub vae_sec: f64,
    pub te_sec: f64,
    pub total_sec: f64,
}

pub fn precompute_dataset(cfg: &PrecomputeConfig) -> Result<PrecomputeReport, String> {
    let t0 = Instant::now();
    if cfg.width < 16 || cfg.height < 16 || (cfg.width % 16) != 0 || (cfg.height % 16) != 0 {
        return Err(format!(
            "precompute_dataset: target resolution {}x{} must be >= 16 and divisible by 16",
            cfg.width, cfg.height
        ));
    }
    if !cfg.images_dir.is_dir() {
        return Err(format!(
            "images_dir does not exist: {}",
            cfg.images_dir.display()
        ));
    }
    std::fs::create_dir_all(&cfg.out_dir)
        .map_err(|e| format!("Failed creating out_dir {}: {e}", cfg.out_dir.display()))?;
    if let Some(cdir) = &cfg.canary_out_dir {
        std::fs::create_dir_all(cdir)
            .map_err(|e| format!("Failed creating canary_out_dir {}: {e}", cdir.display()))?;
    }

    let mut image_files: Vec<PathBuf> = std::fs::read_dir(&cfg.images_dir)
        .map_err(|e| format!("Failed listing {}: {e}", cfg.images_dir.display()))?
        .filter_map(|e| e.ok().map(|de| de.path()))
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|x| x.to_str())
                    .map(|x| {
                        let lx = x.to_ascii_lowercase();
                        matches!(lx.as_str(), "png" | "jpg" | "jpeg" | "webp")
                    })
                    .unwrap_or(false)
        })
        .collect();
    image_files.sort();
    if image_files.is_empty() {
        return Err(format!(
            "No supported images (.png/.jpg/.jpeg/.webp) found in {}",
            cfg.images_dir.display()
        ));
    }

    struct PendingItem {
        img_path: PathBuf,
        stem: String,
        caption: String,
        bw: u32,
        bh: u32,
        out_file: PathBuf,
    }

    let mut seen_stems: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut items: Vec<PendingItem> = Vec::with_capacity(image_files.len());
    let target_area = (cfg.width as u64).saturating_mul(cfg.height as u64);

    for p in image_files {
        let stem = p
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("Invalid filename: {}", p.display()))?
            .to_string();
        if let Some(prev) = seen_stems.insert(stem.clone(), p.clone()) {
            return Err(format!(
                "Duplicate dataset image stem {stem:?}: {} and {}",
                prev.display(),
                p.display()
            ));
        }
        let cap_path = p.with_extension("txt");
        if !cap_path.is_file() {
            return Err(format!("Missing caption file {}", cap_path.display()));
        }
        let caption = std::fs::read_to_string(&cap_path)
            .map_err(|e| format!("Failed reading caption {}: {e}", cap_path.display()))?
            .trim()
            .to_string();
        let (bw, bh) = if cfg.use_bucketing {
            let (ow, oh) = probe_image_dimensions(&p)?;
            pick_bucket_reso(ow, oh, target_area, cfg.min_reso, cfg.max_reso, cfg.reso_step)
        } else {
            (cfg.width, cfg.height)
        };
        if (bw % 16) != 0 || (bh % 16) != 0 || bw < 16 || bh < 16 {
            return Err(format!(
                "Image {} resolution {bw}x{bh} must be divisible by 16",
                p.display()
            ));
        }
        let out_file = cfg.out_dir.join(format!("{stem}.safetensors"));
        items.push(PendingItem {
            img_path: p,
            stem,
            caption,
            bw,
            bh,
            out_file,
        });
    }

    let dev = CudaDevice::init(cfg.device_id)?;

    // Stage 1: Sequential VAE encode (keep only host F32 latents, then drop VAE)
    let t_vae0 = Instant::now();
    let mut encoded_latents: BTreeMap<String, (Vec<f32>, usize, usize)> = BTreeMap::new();
    {
        let pending_vae: Vec<&PendingItem> = items
            .iter()
            .filter(|it| cfg.overwrite || !it.out_file.exists())
            .collect();
        if !pending_vae.is_empty() {
            let vae = WanVaeEncoder::load(&dev, &cfg.vae_path)?;
            for it in pending_vae {
                let (pixels_nhwc, _, _) = load_and_preprocess_image(&it.img_path, it.bw, it.bh)?;
                let lat_bf16 = vae.encode_nhwc(&dev, &pixels_nhwc, it.bh as usize, it.bw as usize)?;
                let lat_f32: Vec<f32> = lat_bf16.into_iter().map(|v| v.to_f32()).collect();
                encoded_latents.insert(
                    it.stem.clone(),
                    (lat_f32, (it.bh / 8) as usize, (it.bw / 8) as usize),
                );
            }
            drop(vae);
            dev.sync()?;
        }
    }
    let vae_sec = t_vae0.elapsed().as_secs_f64();

    // Stage 2: Sequential Text Encoding (Qwen3 + T5 tokenizer + LLMAdapter)
    let t_te0 = Instant::now();
    let mut n_canaries = 0usize;
    let need_dataset_te = !encoded_latents.is_empty();
    let pending_canaries = if let Some(cdir) = &cfg.canary_out_dir {
        let (prompts, _) = load_canary_prompts(cfg.canary_prompts_path.as_deref())?;
        let any_missing = (0..prompts.len())
            .any(|idx| cfg.overwrite || !cdir.join(format!("canary_{idx:03}.safetensors")).exists());
        if any_missing || cfg.overwrite {
            Some((cdir.clone(), prompts))
        } else {
            n_canaries = prompts.len();
            None
        }
    } else {
        None
    };

    if need_dataset_te || pending_canaries.is_some() {
        let q_tok = QwenTokenizer::from_dir(&cfg.qwen_tok_dir)?;
        let t_tok = T5Tokenizer::from_json_file(&cfg.t5_tok_path)?;
        let qwen_enc = Qwen3Encoder::load(&dev, &cfg.qwen3_path)?;
        let adapter = LlmAdapter::load(&dev, &cfg.dit_path)?;

        let encode_prompt = |text: &str| -> Result<(Vec<Bf16>, usize), String> {
            let qwen_ids = normalize_qwen_ids(&q_tok.encode(text), cfg.max_len);
            let t5_ids = normalize_t5_ids(&t_tok.encode(text), cfg.max_len, t_tok.eos_id());
            let qwen_hidden = qwen_enc.encode(&dev, &qwen_ids)?;
            let raw = adapter.forward(
                &dev,
                &qwen_hidden,
                qwen_ids.len(),
                &t5_ids,
                None,
                None,
            )?;
            if cfg.pad_context > 0 {
                Ok((
                    pad_or_truncate_context_bf16(&raw, t5_ids.len(), cfg.pad_context)?,
                    cfg.pad_context,
                ))
            } else {
                Ok((raw, t5_ids.len()))
            }
        };

        for it in &items {
            if let Some((lat_f32, h_lat, w_lat)) = encoded_latents.remove(&it.stem) {
                let (context_bf16, ctx_len) = encode_prompt(&it.caption)?;
                let sample = CachedSample {
                    stem: it.stem.clone(),
                    width: it.bw as usize,
                    height: it.bh as usize,
                    h_lat,
                    w_lat,
                    latent_f32: lat_f32,
                    context_bf16,
                    ctx_len,
                    prompt: it.caption.clone(),
                };
                save_cached_sample(&it.out_file, &sample)?;
            }
        }

        if let Some((cdir, prompts)) = pending_canaries {
            let h_lat = (cfg.height / 8) as usize;
            let w_lat = (cfg.width / 8) as usize;
            for (idx, prompt) in prompts.iter().enumerate() {
                let c_path = cdir.join(format!("canary_{idx:03}.safetensors"));
                if cfg.overwrite || !c_path.exists() {
                    let seed = 2026u64.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let lat_f32 =
                        generate_smooth_canary_latent(DIT_IN_CHANNELS, 1, h_lat, w_lat, seed, 0.5);
                    let (context_bf16, ctx_len) = encode_prompt(prompt)?;
                    let sample = CachedSample {
                        stem: format!("canary_{idx:03}"),
                        width: cfg.width as usize,
                        height: cfg.height as usize,
                        h_lat,
                        w_lat,
                        latent_f32: lat_f32,
                        context_bf16,
                        ctx_len,
                        prompt: prompt.clone(),
                    };
                    save_cached_sample(&c_path, &sample)?;
                }
                n_canaries += 1;
            }
        }

        drop(adapter);
        drop(qwen_enc);
        dev.sync()?;
    }
    let te_sec = t_te0.elapsed().as_secs_f64();
    let total_sec = t0.elapsed().as_secs_f64();

    Ok(PrecomputeReport {
        num_dataset_samples: items.len(),
        num_canaries: n_canaries,
        vae_sec,
        te_sec,
        total_sec,
    })
}

// ============================================================================
// Resolution-aware WorkspaceCache (prevents 2x VRAM spikes across resolutions)
// ============================================================================

#[derive(Default)]
pub struct WorkspaceCache {
    eval: Option<DiTWorkspace>,
    eval_key: Option<(usize, usize, usize, usize)>,
    train: Option<DiTTrainWorkspace>,
    train_key: Option<(usize, usize, usize, usize, usize)>,
    grad_ckpt: GradCkptConfig,
}

impl WorkspaceCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_grad_ckpt(&mut self, cfg: GradCkptConfig) {
        if self.grad_ckpt != cfg {
            self.grad_ckpt = cfg;
            self.train = None;
            self.train_key = None;
        }
    }

    pub fn release_train(&mut self) {
        self.train = None;
        self.train_key = None;
    }

    pub fn release_eval(&mut self) {
        self.eval = None;
        self.eval_key = None;
    }

    pub fn clear(&mut self) {
        self.train = None;
        self.train_key = None;
        self.eval = None;
        self.eval_key = None;
    }

    pub fn preallocate_train_for_samples(
        &mut self,
        samples: &[CachedSample],
        extra_samples: &[CachedSample],
        max_rank: usize,
    ) -> Result<(), String> {
        let mut best_hw: Option<(usize, usize)> = None;
        let mut best_area = 0usize;
        let mut max_ctx = 0usize;
        for s in samples.iter().chain(extra_samples.iter()) {
            let area = s.h_lat.saturating_mul(s.w_lat);
            if area > best_area {
                best_area = area;
                best_hw = Some((s.h_lat, s.w_lat));
            }
            if s.ctx_len > max_ctx {
                max_ctx = s.ctx_len;
            }
        }
        if let Some((best_h, best_w)) = best_hw {
            if max_ctx > 0 {
                let _ = self.get_train(best_h, best_w, max_ctx, max_rank)?;
            }
        }
        Ok(())
    }

    pub fn get_eval(
        &mut self,
        h_lat: usize,
        w_lat: usize,
        ctx_len: usize,
        max_lora_rank: usize,
    ) -> Result<&mut DiTWorkspace, String> {
        let fast_hit = matches!(
            self.eval_key,
            Some((kh, kw, kc, kr)) if kh == h_lat && kw == w_lat && kc == ctx_len && kr >= max_lora_rank
        );
        if !fast_hit {
            let reconfigured = if let Some(ref mut ws) = self.eval {
                ws.try_reconfigure(1, h_lat, w_lat, ctx_len, max_lora_rank)?
            } else {
                false
            };
            if reconfigured {
                self.eval_key = Some((h_lat, w_lat, ctx_len, max_lora_rank));
            } else {
                // Drop BOTH train & eval workspaces BEFORE allocating to prevent 2x VRAM spikes on 8 GiB GPUs.
                self.train = None;
                self.train_key = None;
                self.eval = None;
                self.eval_key = None;
                self.eval = Some(DiTWorkspace::new_with_max_lora_rank(
                    1,
                    h_lat,
                    w_lat,
                    ctx_len,
                    max_lora_rank,
                )?);
                self.eval_key = Some((h_lat, w_lat, ctx_len, max_lora_rank));
            }
        }
        Ok(self.eval.as_mut().expect("eval workspace initialized"))
    }

    pub fn get_train(
        &mut self,
        h_lat: usize,
        w_lat: usize,
        ctx_len: usize,
        max_rank: usize,
    ) -> Result<&mut DiTTrainWorkspace, String> {
        self.get_train_with_sketch(h_lat, w_lat, ctx_len, max_rank, 256)
    }

    pub fn get_train_with_sketch(
        &mut self,
        h_lat: usize,
        w_lat: usize,
        ctx_len: usize,
        max_rank: usize,
        max_sketch_k: usize,
    ) -> Result<&mut DiTTrainWorkspace, String> {
        let req_rank = max_rank.max(1);
        let req_sketch = max_sketch_k.max(1);
        let fast_hit = matches!(
            self.train_key,
            Some((kh, kw, kc, kr, ks))
                if kh == h_lat && kw == w_lat && kc == ctx_len && kr >= req_rank && ks >= req_sketch
        );
        if !fast_hit {
            let reconfigured = if let Some(ref mut ws) = self.train {
                ws.try_reconfigure(1, h_lat, w_lat, ctx_len, req_rank, req_sketch)?
            } else {
                false
            };
            if reconfigured {
                self.train_key = Some((h_lat, w_lat, ctx_len, req_rank, req_sketch));
            } else {
                // Drop old training (and any stale eval) workspace BEFORE allocating the new one.
                self.train = None;
                self.train_key = None;
                self.eval = None;
                self.eval_key = None;
                self.train = Some(DiTTrainWorkspace::new_with_config(
                    1,
                    h_lat,
                    w_lat,
                    ctx_len,
                    req_rank,
                    req_sketch,
                    self.grad_ckpt,
                )?);
                self.train_key = Some((h_lat, w_lat, ctx_len, req_rank, req_sketch));
            }
        }
        Ok(self.train.as_mut().expect("train workspace initialized"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha256_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn test_smooth_canary_latent_and_strided_and_prompts() {
        let l1 = generate_smooth_canary_latent(16, 1, 16, 16, 2026, 0.5);
        let l2 = generate_smooth_canary_latent(16, 1, 16, 16, 2026, 0.5);
        assert_eq!(l1, l2);
        let mean = l1.iter().map(|&v| v as f64).sum::<f64>() / l1.len() as f64;
        let var = l1
            .iter()
            .map(|&v| {
                let d = (v as f64) - mean;
                d * d
            })
            .sum::<f64>()
            / ((l1.len() - 1) as f64);
        assert!((var.sqrt() - 0.5).abs() < 1e-4, "std={}", var.sqrt());

        assert_eq!(select_strided(10, 4), vec![0, 2, 5, 7]);
        assert_eq!(select_strided(3, 5), vec![0, 1, 2]);
        assert_eq!(select_strided(5, 1), vec![0]);

        let (def_prompts, def_hash) = load_canary_prompts(None).unwrap();
        assert_eq!(def_prompts.len(), 32);
        assert_eq!(def_hash.len(), 64);

        let dir = std::env::temp_dir();
        let json_p = dir.join(format!("tsuki_can_{}.json", std::process::id()));
        std::fs::write(&json_p, r#"{"prompts": ["p1", " p2 ", ""]}"#).unwrap();
        let (jp, _) = load_canary_prompts(Some(&json_p)).unwrap();
        assert_eq!(jp, vec!["p1", "p2"]);
        std::fs::write(&json_p, r#"{"prompts": ["p1", 123]}"#).unwrap();
        assert!(load_canary_prompts(Some(&json_p)).is_err());
        let _ = std::fs::remove_file(&json_p);
    }

    #[test]
    fn test_cached_sample_safetensors_roundtrip() {
        let samples = make_synthetic_samples(1, 8, 10, 16, 777, "unit");
        let s = &samples[0];
        let tmp = std::env::temp_dir().join(format!("tsuki_sample_rt_{}.safetensors", std::process::id()));
        save_cached_sample(&tmp, s).unwrap();
        let loaded = load_cached_sample(&tmp).unwrap();
        assert_eq!(loaded.stem, "unit_000");
        assert_eq!(loaded.h_lat, 8);
        assert_eq!(loaded.w_lat, 10);
        assert_eq!(loaded.ctx_len, 16);
        assert_eq!(loaded.latent_f32, s.latent_f32);
        assert_eq!(loaded.context_bf16.len(), s.context_bf16.len());
        for (a, b) in loaded.context_bf16.iter().zip(s.context_bf16.iter()) {
            assert_eq!(a.0, b.0);
        }
        let h1 = compute_canary_content_hash(&[loaded.clone()], Some("abc"));
        let h2 = compute_canary_content_hash(&[loaded], Some("abc"));
        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 24);
        let _ = std::fs::remove_file(&tmp);
    }
}
