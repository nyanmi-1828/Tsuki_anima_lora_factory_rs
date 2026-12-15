//! Pure Rust T5 SentencePiece Unigram tokenizer with Precompiled charsmap normalizer.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::json::{parse_json, JsonValue};

struct PrecompiledNormalizer {
    trie: Vec<u32>,
    pool: Vec<u8>,
}

fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u8;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            break;
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err(format!("Invalid base64 byte {b}")),
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

impl PrecompiledNormalizer {
    fn from_base64(b64: &str) -> Result<Self, String> {
        let raw = decode_base64(b64)?;
        if raw.len() < 4 {
            return Err("precompiled_charsmap too short".to_string());
        }
        let trie_bytes = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        if 4 + trie_bytes > raw.len() || trie_bytes % 4 != 0 {
            return Err(format!(
                "Invalid precompiled_charsmap header: trie_bytes={trie_bytes}, total={}",
                raw.len()
            ));
        }
        let mut trie = Vec::with_capacity(trie_bytes / 4);
        for ch in raw[4..4 + trie_bytes].chunks_exact(4) {
            trie.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }
        let pool = raw[4 + trie_bytes..].to_vec();
        Ok(Self { trie, pool })
    }

    fn common_prefix_lookup(&self, slice: &[u8]) -> Option<(usize, &str)> {
        if self.trie.is_empty() || slice.is_empty() {
            return None;
        }
        let mut node_pos = 0usize;
        let mut unit = self.trie[0];
        let mut offset = ((unit >> 10) << if (unit & 0x200) != 0 { 8 } else { 0 }) as usize;
        node_pos ^= offset;

        let mut best: Option<(usize, &str)> = None;
        for (i, &b) in slice.iter().enumerate() {
            if b == 0 {
                break;
            }
            node_pos ^= b as usize;
            let Some(&next_unit) = self.trie.get(node_pos) else {
                break;
            };
            // Bit 31 marks a leaf-value unit (not a transition node), lower 8 bits hold transition byte label.
            if (next_unit & 0x8000_00FF) != (b as u32) {
                break;
            }
            unit = next_unit;
            offset = ((unit >> 10) << if (unit & 0x200) != 0 { 8 } else { 0 }) as usize;
            node_pos ^= offset;
            if (unit & 0x100) != 0 {
                let Some(&leaf) = self.trie.get(node_pos) else {
                    break;
                };
                if (leaf & 0x8000_0000) != 0 {
                    let pool_off = (leaf & 0x7FFF_FFFF) as usize;
                    if pool_off < self.pool.len() {
                        let tail = &self.pool[pool_off..];
                        let nul = tail.iter().position(|&c| c == 0).unwrap_or(tail.len());
                        if let Ok(rep) = std::str::from_utf8(&tail[..nul]) {
                            best = Some((i + 1, rep));
                        }
                    }
                }
            }
        }
        best
    }

    fn normalize(&self, input: &str) -> String {
        let bytes = input.as_bytes();
        let mut out = String::with_capacity(input.len());
        let mut pos = 0usize;
        while pos < bytes.len() {
            if let Some((consumed, rep)) = self.common_prefix_lookup(&bytes[pos..]) {
                out.push_str(rep);
                pos += consumed;
            } else {
                let ch = input[pos..].chars().next().unwrap();
                out.push(ch);
                pos += ch.len_utf8();
            }
        }
        out
    }
}

pub struct T5Tokenizer {
    vocab: HashMap<String, (u32, f64)>,
    max_piece_bytes: usize,
    special_tokens: Vec<(String, u32)>,
    normalizer: Option<PrecompiledNormalizer>,
    unk_id: u32,
    eos_id: u32,
}

impl T5Tokenizer {
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let path_ref = path.as_ref();
        let text = fs::read_to_string(path_ref)
            .map_err(|e| format!("Failed reading {:?}: {e}", path_ref))?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let root = parse_json(text)?;
        let obj = root
            .as_object()
            .ok_or_else(|| "T5 tokenizer.json root must be object".to_string())?;

        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        let mut eos_id = 1u32;
        if let Some(added) = obj.get("added_tokens").and_then(|v| v.as_array()) {
            for item in added {
                if let Some(m) = item.as_object() {
                    if let (Some(id), Some(content)) = (
                        m.get("id").and_then(|v| v.as_u64()),
                        m.get("content").and_then(|v| v.as_str()),
                    ) {
                        special_tokens.push((content.to_string(), id as u32));
                        if content == "</s>" {
                            eos_id = id as u32;
                        }
                    }
                }
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

        let normalizer = match obj.get("normalizer") {
            None | Some(JsonValue::Null) => None,
            Some(norm_val) => {
                let norm_obj = norm_val
                    .as_object()
                    .ok_or_else(|| "T5 tokenizer.json 'normalizer' must be object or null".to_string())?;
                let norm_type = norm_obj
                    .get("type")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| "T5 tokenizer.json 'normalizer' missing 'type'".to_string())?;
                if norm_type == "Precompiled" {
                    let b64 = norm_obj
                        .get("precompiled_charsmap")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| "T5 Precompiled normalizer missing 'precompiled_charsmap'".to_string())?;
                    Some(PrecompiledNormalizer::from_base64(b64)?)
                } else if norm_type == "Sequence" {
                    let arr = norm_obj
                        .get("normalizers")
                        .and_then(|v| v.as_array())
                        .ok_or_else(|| "T5 Sequence normalizer missing 'normalizers' array".to_string())?;
                    let mut found: Option<PrecompiledNormalizer> = None;
                    for item in arr {
                        let m = item
                            .as_object()
                            .ok_or_else(|| "T5 Sequence normalizer entry must be object".to_string())?;
                        if m.get("type").and_then(|v| v.as_str()) == Some("Precompiled") {
                            let b64 = m
                                .get("precompiled_charsmap")
                                .and_then(|v| v.as_str())
                                .ok_or_else(|| {
                                    "T5 Precompiled normalizer entry missing 'precompiled_charsmap'"
                                        .to_string()
                                })?;
                            found = Some(PrecompiledNormalizer::from_base64(b64)?);
                            break;
                        }
                    }
                    found
                } else {
                    None
                }
            }
        };

        let model = obj
            .get("model")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "T5 tokenizer.json missing 'model'".to_string())?;
        let unk_id = model
            .get("unk_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(2) as u32;
        let vocab_arr = model
            .get("vocab")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "T5 model missing 'vocab' array".to_string())?;

        let mut vocab = HashMap::with_capacity(vocab_arr.len());
        let mut max_piece_bytes = 0usize;
        for (idx, entry) in vocab_arr.iter().enumerate() {
            let pair = entry
                .as_array()
                .ok_or_else(|| format!("T5 vocab entry {idx} not array"))?;
            if pair.len() != 2 {
                continue;
            }
            let piece = pair[0]
                .as_str()
                .ok_or_else(|| format!("T5 vocab entry {idx} piece not string"))?;
            let score = pair[1]
                .as_f64()
                .ok_or_else(|| format!("T5 vocab entry {idx} score not float"))?;
            if piece.len() > max_piece_bytes {
                max_piece_bytes = piece.len();
            }
            vocab.insert(piece.to_string(), (idx as u32, score));
        }

        Ok(Self {
            vocab,
            max_piece_bytes,
            special_tokens,
            normalizer,
            unk_id,
            eos_id,
        })
    }

    fn normalize_segment(&self, seg: &str) -> String {
        // 1) SentencePiece Precompiled charsmap
        let pre = match &self.normalizer {
            Some(n) => n.normalize(seg),
            None => seg.to_string(),
        };
        // 2) Strip(strip_left=false, strip_right=true)
        let stripped = pre.trim_end();
        if stripped.is_empty() {
            return String::new();
        }
        // 3) Replace(Regex(" {2,}"), "▁")
        let mut collapsed = String::with_capacity(stripped.len() + 4);
        let mut space_run = 0usize;
        for ch in stripped.chars() {
            if ch == ' ' {
                space_run += 1;
            } else {
                if space_run >= 2 {
                    collapsed.push('▁');
                } else if space_run == 1 {
                    collapsed.push(' ');
                }
                space_run = 0;
                collapsed.push(ch);
            }
        }
        if space_run >= 2 {
            collapsed.push('▁');
        } else if space_run == 1 {
            collapsed.push(' ');
        }

        // 4) Metaspace(replacement="▁", add_prefix_space=true, prepend_scheme="first")
        let mut out = String::with_capacity(collapsed.len() + 8);
        let first_ch = collapsed.chars().next();
        if first_ch != Some(' ') && first_ch != Some('▁') {
            out.push('▁');
        }
        for ch in collapsed.chars() {
            if ch == ' ' {
                out.push('▁');
            } else {
                out.push(ch);
            }
        }
        out
    }

    fn viterbi_segment(&self, token: &str, out: &mut Vec<u32>) {
        if token.is_empty() {
            return;
        }
        // Character byte boundaries [0, ..., token.len()]
        let mut char_bounds: Vec<usize> = token.char_indices().map(|(i, _)| i).collect();
        char_bounds.push(token.len());
        let n_chars = char_bounds.len() - 1;

        #[derive(Clone, Copy)]
        struct Node {
            score: f64,
            prev_char: usize,
            id: u32,
            is_unk: bool,
        }

        let mut dp = vec![
            Node {
                score: f64::NEG_INFINITY,
                prev_char: 0,
                id: self.unk_id,
                is_unk: false,
            };
            n_chars + 1
        ];
        dp[0].score = 0.0;

        for start_c in 0..n_chars {
            let cur_score = dp[start_c].score;
            if !cur_score.is_finite() {
                continue;
            }
            let start_b = char_bounds[start_c];
            let mut matched_any = false;

            for end_c in (start_c + 1)..=n_chars {
                let end_b = char_bounds[end_c];
                if end_b - start_b > self.max_piece_bytes {
                    break;
                }
                let sub = &token[start_b..end_b];
                if let Some(&(id, piece_score)) = self.vocab.get(sub) {
                    matched_any = true;
                    let cand = cur_score + piece_score;
                    if cand > dp[end_c].score {
                        dp[end_c] = Node {
                            score: cand,
                            prev_char: start_c,
                            id,
                            is_unk: false,
                        };
                    }
                }
            }

            if !matched_any || !dp[start_c + 1].score.is_finite() {
                // Unknown single-char penalty fallback (SentencePiece Unigram)
                let cand = cur_score - 100.0;
                if cand > dp[start_c + 1].score {
                    dp[start_c + 1] = Node {
                        score: cand,
                        prev_char: start_c,
                        id: self.unk_id,
                        is_unk: true,
                    };
                }
            }
        }

        let mut rev_ids: Vec<(u32, bool)> = Vec::new();
        let mut cur = n_chars;
        while cur > 0 {
            let n = dp[cur];
            rev_ids.push((n.id, n.is_unk));
            cur = n.prev_char;
        }
        rev_ids.reverse();

        let mut prev_was_unk = false;
        for (id, is_unk) in rev_ids {
            if is_unk && prev_was_unk {
                continue;
            }
            out.push(id);
            prev_was_unk = is_unk;
        }
    }

    fn encode_segment(&self, seg: &str, out: &mut Vec<u32>) {
        let norm = self.normalize_segment(seg);
        if norm.is_empty() {
            return;
        }
        // Metaspace pre_tokenizer default split=true splits at '▁' keeping '▁' as prefix of each piece
        let bytes = norm.as_bytes();
        let meta = "▁".as_bytes();
        let mut start = 0usize;
        let mut i = if norm.starts_with('▁') { meta.len() } else { 0 };
        while i < bytes.len() {
            if bytes[i..].starts_with(meta) {
                self.viterbi_segment(&norm[start..i], out);
                start = i;
                i += meta.len();
            } else {
                let ch = norm[i..].chars().next().unwrap();
                i += ch.len_utf8();
            }
        }
        if start < norm.len() {
            self.viterbi_segment(&norm[start..], out);
        }
    }

    #[inline]
    pub fn eos_id(&self) -> u32 {
        self.eos_id
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut pos = 0usize;
        while pos < text.len() {
            let mut next_hit: Option<(usize, usize, u32)> = None;
            for (tok, id) in &self.special_tokens {
                if let Some(rel) = text[pos..].find(tok.as_str()) {
                    let abs = pos + rel;
                    let replace = match next_hit {
                        None => true,
                        Some((best_abs, best_len, _)) => {
                            abs < best_abs || (abs == best_abs && tok.len() > best_len)
                        }
                    };
                    if replace {
                        next_hit = Some((abs, tok.len(), *id));
                    }
                }
            }
            if let Some((abs, len, id)) = next_hit {
                if abs > pos {
                    self.encode_segment(&text[pos..abs], &mut ids);
                }
                ids.push(id);
                pos = abs + len;
            } else {
                self.encode_segment(&text[pos..], &mut ids);
                break;
            }
        }
        ids.push(self.eos_id);
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decode_base64_and_viterbi_basic() {
        assert_eq!(decode_base64("SGVsbG8=").unwrap(), b"Hello");
        assert_eq!(decode_base64("YQ==").unwrap(), b"a");
    }

    #[test]
    fn test_darts_ext_shift_8_and_leaf_guard() {
        let mut trie = vec![0u32; 512];
        // Root offset = 1 (no ext)
        trie[0] = 1u32 << 10;
        let idx_a = 1usize ^ (b'a' as usize);
        // Transition for 'a' sets has_leaf (0x100), ext (0x200), base offset = 1 -> true leaf at idx_a ^ 256
        trie[idx_a] = (1u32 << 10) | 0x200 | 0x100 | (b'a' as u32);
        trie[idx_a ^ 256] = 0x8000_0000;
        // Trap leaf at wrong shift (<< 3 -> ^ 8)
        trie[idx_a ^ 8] = 0x8000_0003;

        // Trap leaf value masquerading with label byte 'z' at root ^ 'z'
        trie[1usize ^ (b'z' as usize)] = 0x8000_0000 | (b'z' as u32);

        let norm = PrecompiledNormalizer {
            trie,
            pool: b"OK\0BAD\0".to_vec(),
        };
        assert_eq!(norm.common_prefix_lookup(b"a"), Some((1, "OK")));
        assert_eq!(norm.common_prefix_lookup(b"z"), None);
    }

    #[test]
    fn test_t5_malformed_normalizer_errors() {
        let bad = r#"{
            "normalizer": {"type": "Sequence", "normalizers": [{"type": "Precompiled", "precompiled_charsmap": "!!!"}]},
            "model": {"unk_id": 2, "vocab": [["<unk>", 0.0], ["</s>", 0.0]]}
        }"#;
        assert!(T5Tokenizer::from_json_str(bad).is_err());
    }
}
