//! Zero-dependency streaming Safetensors reader & writer (no full-file mmap/load).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::bf16::{f16_to_bf16, f16_to_f32, Bf16};
use crate::json::{parse_json, JsonValue};

#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DType {
    F64,
    F32,
    F16,
    BF16,
    F8E4M3,
    F8E5M2,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    BOOL,
}

impl DType {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "F64" => Ok(Self::F64),
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "F8_E4M3" => Ok(Self::F8E4M3),
            "F8_E5M2" => Ok(Self::F8E5M2),
            "I64" => Ok(Self::I64),
            "I32" => Ok(Self::I32),
            "I16" => Ok(Self::I16),
            "I8" => Ok(Self::I8),
            "U64" => Ok(Self::U64),
            "U32" => Ok(Self::U32),
            "U16" => Ok(Self::U16),
            "U8" => Ok(Self::U8),
            "BOOL" => Ok(Self::BOOL),
            _ => Err(format!("Unsupported Safetensors dtype: {s:?}")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F64 => "F64",
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::F8E4M3 => "F8_E4M3",
            Self::F8E5M2 => "F8_E5M2",
            Self::I64 => "I64",
            Self::I32 => "I32",
            Self::I16 => "I16",
            Self::I8 => "I8",
            Self::U64 => "U64",
            Self::U32 => "U32",
            Self::U16 => "U16",
            Self::U8 => "U8",
            Self::BOOL => "BOOL",
        }
    }

    #[inline]
    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::F64 | Self::I64 | Self::U64 => 8,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::BF16 | Self::I16 | Self::U16 => 2,
            Self::F8E4M3 | Self::F8E5M2 | Self::I8 | Self::U8 | Self::BOOL => 1,
        }
    }

    #[inline]
    pub const fn is_floating(self) -> bool {
        matches!(
            self,
            Self::F64 | Self::F32 | Self::F16 | Self::BF16 | Self::F8E4M3 | Self::F8E5M2
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data_offsets: (usize, usize),
}

impl TensorMeta {
    pub fn num_elems(&self) -> usize {
        self.shape.iter().copied().product()
    }

    pub fn byte_len(&self) -> usize {
        self.data_offsets.1 - self.data_offsets.0
    }
}

#[inline]
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = ((b as u32) & 0x80) << 24;
    let exp = ((b >> 3) & 0x0F) as u32;
    let mant = (b & 0x07) as u32;
    if exp == 15 && mant == 7 {
        return f32::NAN;
    }
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: mant * 2^-9
        let val = (mant as f32) * (2.0f32).powi(-9);
        return if sign != 0 { -val } else { val };
    }
    let val = (1.0 + (mant as f32) / 8.0) * (2.0f32).powi((exp as i32) - 7);
    if sign != 0 { -val } else { val }
}

#[inline]
pub fn fp8_e5m2_to_f32(b: u8) -> f32 {
    let sign = ((b as u32) & 0x80) << 24;
    let exp = ((b >> 2) & 0x1F) as u32;
    let mant = (b & 0x03) as u32;
    if exp == 31 {
        if mant == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::NAN;
    }
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = (mant as f32) * (2.0f32).powi(-16);
        return if sign != 0 { -val } else { val };
    }
    let val = (1.0 + (mant as f32) / 4.0) * (2.0f32).powi((exp as i32) - 15);
    if sign != 0 { -val } else { val }
}

/// Streaming Safetensors reader backed only by buffered file seeking (zero mmap).
pub struct SafetensorsFile {
    path: PathBuf,
    file: Mutex<File>,
    file_len: u64,
    data_start: u64,
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, TensorMeta>,
}

impl SafetensorsFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path_buf = path.as_ref().to_path_buf();
        let f = File::open(&path_buf)
            .map_err(|e| format!("Failed to open Safetensors {:?}: {e}", path_buf))?;
        let file_len = f
            .metadata()
            .map_err(|e| format!("Failed to stat {:?}: {e}", path_buf))?
            .len();
        if file_len < 8 {
            return Err(format!("Safetensors file too small ({file_len} bytes): {:?}", path_buf));
        }

        let mut reader = BufReader::new(f);
        let mut len_buf = [0u8; 8];
        reader
            .read_exact(&mut len_buf)
            .map_err(|e| format!("Failed reading header length from {:?}: {e}", path_buf))?;
        let header_len = u64::from_le_bytes(len_buf);
        const MAX_HEADER_BYTES: u64 = 256 * 1024 * 1024;
        if header_len == 0 || header_len > MAX_HEADER_BYTES || 8 + header_len > file_len {
            return Err(format!(
                "Invalid Safetensors header_len={header_len} (file_len={file_len}) in {:?}",
                path_buf
            ));
        }

        let mut header_bytes = vec![0u8; header_len as usize];
        reader
            .read_exact(&mut header_bytes)
            .map_err(|e| format!("Failed reading header JSON from {:?}: {e}", path_buf))?;
        let header_str = std::str::from_utf8(&header_bytes)
            .map_err(|e| format!("Safetensors header is not valid UTF-8: {e}"))?;

        let root = parse_json(header_str)?;
        let JsonValue::Object(root_map) = root else {
            return Err("Safetensors header root must be a JSON object".to_string());
        };

        let data_start = 8u64 + header_len;
        let data_total_bytes = (file_len - data_start) as usize;
        let mut metadata = BTreeMap::new();
        let mut tensors = BTreeMap::new();

        for (key, val) in root_map {
            if key == "__metadata__" {
                if let JsonValue::Object(meta_obj) = val {
                    for (mk, mv) in meta_obj {
                        if let JsonValue::String(ms) = mv {
                            metadata.insert(mk, ms);
                        }
                    }
                }
                continue;
            }
            let JsonValue::Object(mut obj) = val else {
                return Err(format!("Tensor entry {key:?} must be a JSON object"));
            };
            let dtype_val = obj
                .remove("dtype")
                .ok_or_else(|| format!("Tensor {key:?} missing 'dtype'"))?;
            let JsonValue::String(dtype_str) = dtype_val else {
                return Err(format!("Tensor {key:?} 'dtype' must be string"));
            };
            let dtype = DType::from_str(&dtype_str)?;

            let shape_val = obj
                .remove("shape")
                .ok_or_else(|| format!("Tensor {key:?} missing 'shape'"))?;
            let JsonValue::Array(shape_arr) = shape_val else {
                return Err(format!("Tensor {key:?} 'shape' must be array"));
            };
            let mut shape = Vec::with_capacity(shape_arr.len());
            for elem in shape_arr {
                let dim = elem
                    .as_u64()
                    .ok_or_else(|| format!("Tensor {key:?} shape dim must be uint"))?;
                shape.push(dim as usize);
            }

            let off_val = obj
                .remove("data_offsets")
                .ok_or_else(|| format!("Tensor {key:?} missing 'data_offsets'"))?;
            let JsonValue::Array(off_arr) = off_val else {
                return Err(format!("Tensor {key:?} 'data_offsets' must be array"));
            };
            if off_arr.len() != 2 {
                return Err(format!("Tensor {key:?} 'data_offsets' must have 2 elements"));
            }
            let (Some(s_off), Some(e_off)) = (off_arr[0].as_u64(), off_arr[1].as_u64()) else {
                return Err(format!("Tensor {key:?} 'data_offsets' must be uints"));
            };
            let start = s_off as usize;
            let end = e_off as usize;
            if start > end || end > data_total_bytes {
                return Err(format!(
                    "Tensor {key:?} data_offsets [{start}, {end}] out of range (data_len={data_total_bytes})"
                ));
            }
            let expected_elems = shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| format!("Tensor {key:?} element count overflow"))?;
            let expected_bytes = expected_elems
                .checked_mul(dtype.elem_bytes())
                .ok_or_else(|| format!("Tensor {key:?} byte size overflow"))?;
            if end - start != expected_bytes {
                return Err(format!(
                    "Tensor {key:?} size mismatch: offsets span {} bytes, expected {} ({:?} x {:?})",
                    end - start,
                    expected_bytes,
                    shape,
                    dtype
                ));
            }
            tensors.insert(
                key.clone(),
                TensorMeta {
                    name: key,
                    dtype,
                    shape,
                    data_offsets: (start, end),
                },
            );
        }

        let file = reader.into_inner();
        Ok(Self {
            path: path_buf,
            file: Mutex::new(file),
            file_len,
            data_start,
            metadata,
            tensors,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    pub fn data_start(&self) -> u64 {
        self.data_start
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    pub fn tensors(&self) -> &BTreeMap<String, TensorMeta> {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name)
    }

    pub fn read_raw_bytes(&self, name: &str) -> Result<Vec<u8>, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Tensor {name:?} not found in {:?}", self.path))?;
        self.read_range_bytes(name, 0, meta.byte_len())
    }

    pub fn read_range_bytes(
        &self,
        name: &str,
        byte_offset: usize,
        byte_len: usize,
    ) -> Result<Vec<u8>, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Tensor {name:?} not found in {:?}", self.path))?;
        let total = meta.byte_len();
        let end = byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| format!("Byte range overflow for {name:?}"))?;
        if end > total {
            return Err(format!(
                "Byte range [{byte_offset}, {end}) out of bounds for {name:?} (len={total})"
            ));
        }
        let mut buf = vec![0u8; byte_len];
        if byte_len == 0 {
            return Ok(buf);
        }
        let mut f = self
            .file
            .lock()
            .map_err(|_| format!("File lock poisoned for {:?}", self.path))?;
        let abs_offset = self.data_start + (meta.data_offsets.0 + byte_offset) as u64;
        f.seek(SeekFrom::Start(abs_offset))
            .map_err(|e| format!("Seek failed for {name:?} at {abs_offset}: {e}"))?;
        f.read_exact(&mut buf)
            .map_err(|e| format!("Read failed for {name:?} ({byte_len} bytes): {e}"))?;
        Ok(buf)
    }

    pub fn read_rows_raw(
        &self,
        name: &str,
        row_bytes: usize,
        row_indices: &[usize],
    ) -> Result<Vec<u8>, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Tensor {name:?} not found in {:?}", self.path))?;
        if row_bytes == 0 || row_indices.is_empty() {
            return Ok(Vec::new());
        }
        let total = meta.byte_len();
        let total_out = row_indices
            .len()
            .checked_mul(row_bytes)
            .ok_or_else(|| format!("Row read size overflow for {name:?}"))?;
        let mut out = vec![0u8; total_out];
        let mut f = self
            .file
            .lock()
            .map_err(|_| format!("File lock poisoned for {:?}", self.path))?;
        let base_abs = self.data_start + meta.data_offsets.0 as u64;

        for (i, &row_idx) in row_indices.iter().enumerate() {
            let rel = row_idx
                .checked_mul(row_bytes)
                .ok_or_else(|| format!("Row offset overflow for {name:?} row {row_idx}"))?;
            let end = rel
                .checked_add(row_bytes)
                .ok_or_else(|| format!("Row end overflow for {name:?} row {row_idx}"))?;
            if end > total {
                return Err(format!(
                    "Row {row_idx} byte range [{rel}, {end}) out of bounds for {name:?} (len={total})"
                ));
            }
            let abs = base_abs + rel as u64;
            f.seek(SeekFrom::Start(abs))
                .map_err(|e| format!("Seek failed for {name:?} row {row_idx} at {abs}: {e}"))?;
            let dst = &mut out[i * row_bytes..(i + 1) * row_bytes];
            f.read_exact(dst)
                .map_err(|e| format!("Read failed for {name:?} row {row_idx}: {e}"))?;
        }
        Ok(out)
    }

    pub fn read_as_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Tensor {name:?} not found in {:?}", self.path))?;
        let raw = self.read_raw_bytes(name)?;
        let mut out = Vec::with_capacity(meta.num_elems());
        match meta.dtype {
            DType::F32 => {
                for ch in raw.chunks_exact(4) {
                    out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                }
            }
            DType::BF16 => {
                for ch in raw.chunks_exact(2) {
                    out.push(Bf16(u16::from_le_bytes([ch[0], ch[1]])).to_f32());
                }
            }
            DType::F16 => {
                for ch in raw.chunks_exact(2) {
                    out.push(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
                }
            }
            DType::F64 => {
                for ch in raw.chunks_exact(8) {
                    let v = f64::from_le_bytes([
                        ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                    ]);
                    out.push(v as f32);
                }
            }
            DType::F8E4M3 => {
                for &b in &raw {
                    out.push(fp8_e4m3_to_f32(b));
                }
            }
            DType::F8E5M2 => {
                for &b in &raw {
                    out.push(fp8_e5m2_to_f32(b));
                }
            }
            other => {
                return Err(format!(
                    "Tensor {name:?} has non-floating dtype {:?}, cannot read_as_f32",
                    other
                ));
            }
        }
        Ok(out)
    }

    /// Return little-endian BF16 raw bytes directly; BF16 tensors skip intermediate `Vec<Bf16>` copy.
    pub fn read_as_bf16_bytes(&self, name: &str, allow_fp8: bool) -> Result<Vec<u8>, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Tensor {name:?} not found in {:?}", self.path))?;
        match meta.dtype {
            DType::BF16 => self.read_raw_bytes(name),
            DType::F8E4M3 | DType::F8E5M2 if !allow_fp8 => Err(format!(
                "Tensor {name:?} has FP8 dtype {:?} which is disabled for strict BF16 loading",
                meta.dtype
            )),
            DType::F16 | DType::F32 | DType::F64 | DType::F8E4M3 | DType::F8E5M2 => {
                let vals = self.read_as_bf16(name)?;
                let mut out = Vec::with_capacity(vals.len() * 2);
                for v in vals {
                    out.extend_from_slice(&v.0.to_le_bytes());
                }
                Ok(out)
            }
            other => Err(format!(
                "Tensor {name:?} has non-floating dtype {:?}, cannot convert to BF16",
                other
            )),
        }
    }

    pub fn read_as_bf16(&self, name: &str) -> Result<Vec<Bf16>, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Tensor {name:?} not found in {:?}", self.path))?;
        let raw = self.read_raw_bytes(name)?;
        let mut out = Vec::with_capacity(meta.num_elems());
        match meta.dtype {
            DType::BF16 => {
                for ch in raw.chunks_exact(2) {
                    out.push(Bf16(u16::from_le_bytes([ch[0], ch[1]])));
                }
            }
            DType::F16 => {
                for ch in raw.chunks_exact(2) {
                    out.push(f16_to_bf16(u16::from_le_bytes([ch[0], ch[1]])));
                }
            }
            DType::F32 => {
                for ch in raw.chunks_exact(4) {
                    out.push(Bf16::from_f32(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]])));
                }
            }
            DType::F64 => {
                for ch in raw.chunks_exact(8) {
                    let v = f64::from_le_bytes([
                        ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                    ]);
                    out.push(Bf16::from_f32(v as f32));
                }
            }
            DType::F8E4M3 => {
                for &b in &raw {
                    out.push(Bf16::from_f32(fp8_e4m3_to_f32(b)));
                }
            }
            DType::F8E5M2 => {
                for &b in &raw {
                    out.push(Bf16::from_f32(fp8_e5m2_to_f32(b)));
                }
            }
            other => {
                return Err(format!(
                    "Tensor {name:?} has non-floating dtype {:?}, cannot read_as_bf16",
                    other
                ));
            }
        }
        Ok(out)
    }
}

pub struct WriteTensor<'a> {
    pub name: &'a str,
    pub dtype: DType,
    pub shape: &'a [usize],
    pub data: &'a [u8],
}

fn push_json_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_safetensors_impl(
    path: &Path,
    metadata: &BTreeMap<String, String>,
    tensors: &[WriteTensor<'_>],
    fsync: bool,
) -> Result<(), String> {
    // Deterministic sorted order by tensor name
    let mut sorted: Vec<&WriteTensor<'_>> = tensors.iter().collect();
    sorted.sort_by(|a, b| a.name.cmp(b.name));
    for w in sorted.windows(2) {
        if w[0].name == w[1].name {
            return Err(format!("Duplicate tensor name {:?} in write_safetensors", w[0].name));
        }
    }

    let mut cur_offset: usize = 0;
    let mut offsets: Vec<(usize, usize)> = Vec::with_capacity(sorted.len());
    for t in &sorted {
        let num_elems = t
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| format!("Shape overflow for {:?}", t.name))?;
        let expected_bytes = num_elems
            .checked_mul(t.dtype.elem_bytes())
            .ok_or_else(|| format!("Byte size overflow for {:?}", t.name))?;
        if t.data.len() != expected_bytes {
            return Err(format!(
                "Tensor {:?} data.len()={} != expected {}",
                t.name,
                t.data.len(),
                expected_bytes
            ));
        }
        let end = cur_offset + expected_bytes;
        offsets.push((cur_offset, end));
        cur_offset = end;
    }

    let mut json = String::from("{");
    let mut first_entry = true;
    if !metadata.is_empty() {
        first_entry = false;
        json.push_str("\"__metadata__\":{");
        for (i, (k, v)) in metadata.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            push_json_escaped(&mut json, k);
            json.push(':');
            push_json_escaped(&mut json, v);
        }
        json.push('}');
    }
    for (t, (s_off, e_off)) in sorted.iter().zip(offsets.iter()) {
        if !first_entry {
            json.push(',');
        }
        first_entry = false;
        push_json_escaped(&mut json, t.name);
        json.push_str(":{\"dtype\":\"");
        json.push_str(t.dtype.as_str());
        json.push_str("\",\"shape\":[");
        for (i, &dim) in t.shape.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            use std::fmt::Write;
            let _ = write!(json, "{dim}");
        }
        use std::fmt::Write;
        let _ = write!(json, "],\"data_offsets\":[{s_off},{e_off}]}}");
    }
    json.push('}');

    // Pad header length to 8-byte alignment using trailing ASCII spaces
    let rem = json.len() % 8;
    if rem != 0 {
        for _ in 0..(8 - rem) {
            json.push(' ');
        }
    }

    let f = File::create(path)
        .map_err(|e| format!("Failed creating Safetensors {:?}: {e}", path))?;
    let mut writer = BufWriter::new(f);
    let header_len_bytes = (json.len() as u64).to_le_bytes();
    writer
        .write_all(&header_len_bytes)
        .map_err(|e| format!("Write header len failed: {e}"))?;
    writer
        .write_all(json.as_bytes())
        .map_err(|e| format!("Write header json failed: {e}"))?;
    for t in &sorted {
        writer
            .write_all(t.data)
            .map_err(|e| format!("Write tensor {:?} failed: {e}", t.name))?;
    }
    writer.flush().map_err(|e| format!("Flush failed: {e}"))?;
    if fsync {
        let inner = writer
            .into_inner()
            .map_err(|e| format!("BufWriter unwrap failed: {e}"))?;
        inner.sync_all().map_err(|e| format!("sync_all failed: {e}"))?;
    }
    Ok(())
}

pub fn write_safetensors(
    path: impl AsRef<Path>,
    metadata: &BTreeMap<String, String>,
    tensors: &[WriteTensor<'_>],
) -> Result<(), String> {
    write_safetensors_impl(path.as_ref(), metadata, tensors, false)
}

/// Atomically writes a Safetensors file via a sibling `.tmp.<pid>` file + fsync + rename.
pub fn write_safetensors_atomic(
    path: impl AsRef<Path>,
    metadata: &BTreeMap<String, String>,
    tensors: &[WriteTensor<'_>],
) -> Result<(), String> {
    let target = path.as_ref();
    if let Some(parent) = target.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating parent dir {:?}: {e}", parent))?;
        }
    }
    let file_name = target
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("Invalid target path for write_safetensors_atomic: {:?}", target))?;
    let tmp_path = target.with_file_name(format!("{file_name}.tmp.{}", std::process::id()));
    if let Err(e) = write_safetensors_impl(&tmp_path, metadata, tensors, true) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    std::fs::rename(&tmp_path, target).map_err(|e| {
        format!(
            "Failed renaming {:?} -> {:?} (temp file preserved for inspection): {e}",
            tmp_path, target
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_safetensors_write_and_streaming_roundtrip() {
        let mut tmp = std::env::temp_dir();
        tmp.push(format!("tsuki_st_test_{}.safetensors", std::process::id()));

        let mut meta = BTreeMap::new();
        meta.insert("format".to_string(), "pt\n\"v1\"".to_string());

        let f32_vals = [1.25f32, -0.5f32, 3.0f32, 0.0f32];
        let mut f32_bytes = Vec::with_capacity(16);
        for &v in &f32_vals {
            f32_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let bf16_vals = [Bf16::from_f32(2.0), Bf16::from_f32(-1.5)];
        let mut bf16_bytes = Vec::with_capacity(4);
        for &v in &bf16_vals {
            bf16_bytes.extend_from_slice(&v.0.to_le_bytes());
        }

        let tensors = [
            WriteTensor {
                name: "b.weight",
                dtype: DType::BF16,
                shape: &[1, 2],
                data: &bf16_bytes,
            },
            WriteTensor {
                name: "a.weight",
                dtype: DType::F32,
                shape: &[2, 2],
                data: &f32_bytes,
            },
        ];

        write_safetensors(&tmp, &meta, &tensors).expect("write_safetensors");
        let st = SafetensorsFile::open(&tmp).expect("open");
        assert_eq!(st.data_start() % 8, 0);
        assert_eq!(st.metadata().get("format").map(String::as_str), Some("pt\n\"v1\""));
        assert_eq!(st.tensors().len(), 2);

        let a_f32 = st.read_as_f32("a.weight").expect("read a");
        assert_eq!(a_f32, f32_vals);
        let b_bf16 = st.read_as_bf16("b.weight").expect("read b");
        assert_eq!(b_bf16, bf16_vals);
        let b_bytes = st.read_as_bf16_bytes("b.weight", false).expect("bf16 bytes");
        assert_eq!(b_bytes, bf16_bytes);
        let a_bytes = st.read_as_bf16_bytes("a.weight", false).expect("f32->bf16 bytes");
        assert_eq!(a_bytes.len(), 8);
        let row1 = st.read_rows_raw("a.weight", 8, &[1]).expect("row 1");
        assert_eq!(row1, &f32_bytes[8..16]);

        let _ = std::fs::remove_file(&tmp);

        let mut tmp_fp8 = std::env::temp_dir();
        tmp_fp8.push(format!("tsuki_st_fp8_{}.safetensors", std::process::id()));
        let fp8_data = [0x38u8, 0x3cu8];
        write_safetensors(
            &tmp_fp8,
            &BTreeMap::new(),
            &[WriteTensor {
                name: "fp8.weight",
                dtype: DType::F8E4M3,
                shape: &[2],
                data: &fp8_data,
            }],
        )
        .expect("write fp8");
        let st_fp8 = SafetensorsFile::open(&tmp_fp8).expect("open fp8");
        assert!(st_fp8.read_as_bf16_bytes("fp8.weight", false).is_err());
        assert_eq!(st_fp8.read_as_bf16_bytes("fp8.weight", true).unwrap().len(), 4);
        let _ = std::fs::remove_file(&tmp_fp8);

        // Test write_safetensors_atomic (create and overwrite)
        let mut tmp_atomic = std::env::temp_dir();
        tmp_atomic.push(format!("tsuki_st_atomic_{}.safetensors", std::process::id()));
        write_safetensors_atomic(
            &tmp_atomic,
            &meta,
            &[WriteTensor {
                name: "b.weight",
                dtype: DType::BF16,
                shape: &[1, 2],
                data: &bf16_bytes,
            }],
        )
        .expect("atomic create");
        write_safetensors_atomic(
            &tmp_atomic,
            &meta,
            &[WriteTensor {
                name: "a.weight",
                dtype: DType::F32,
                shape: &[2, 2],
                data: &f32_bytes,
            }],
        )
        .expect("atomic overwrite");
        let st_atomic = SafetensorsFile::open(&tmp_atomic).expect("open atomic");
        assert_eq!(st_atomic.read_as_f32("a.weight").unwrap(), f32_vals);
        assert!(st_atomic.tensor("b.weight").is_none());
        let _ = std::fs::remove_file(&tmp_atomic);
    }
}
