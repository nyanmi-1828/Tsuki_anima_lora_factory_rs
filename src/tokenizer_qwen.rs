//! Pure Rust Qwen2.5/Qwen3 byte-level BPE tokenizer matching HF `Qwen2Tokenizer` / `sd-scripts` raw-text tokenization.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

use crate::json::parse_json;

pub struct QwenTokenizer {
    vocab: HashMap<String, u32>,
    bpe_ranks: HashMap<(String, String), usize>,
    special_tokens: Vec<(String, u32)>,
    byte_to_char: [char; 256],
    pub pad_token_id: u32,
}

fn build_gpt2_byte_to_char() -> [char; 256] {
    let mut is_direct = [false; 256];
    for b in 33u8..=126u8 {
        is_direct[b as usize] = true;
    }
    for b in 161u8..=172u8 {
        is_direct[b as usize] = true;
    }
    for b in 174u8..=255u8 {
        is_direct[b as usize] = true;
    }

    let mut table = ['\0'; 256];
    let mut extra = 256u32;
    for b in 0..256usize {
        if is_direct[b] {
            table[b] = char::from_u32(b as u32).unwrap();
        } else {
            table[b] = char::from_u32(extra).unwrap();
            extra += 1;
        }
    }
    table
}

#[inline]
fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

#[inline]
fn is_number(c: char) -> bool {
    c.is_numeric()
}

/// Split a non-special text segment using the exact Qwen2 regex:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn qwen2_pre_tokenize<'a>(text: &'a str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut pos = 0usize;

    while pos < text.len() {
        let rest = &text[pos..];

        // 1) (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if rest.starts_with('\'') && rest.len() >= 2 {
            let b1 = bytes[pos + 1].to_ascii_lowercase();
            let matched_len = if b1 == b's' || b1 == b't' || b1 == b'm' || b1 == b'd' {
                Some(2)
            } else if rest.len() >= 3 {
                let b2 = bytes[pos + 2].to_ascii_lowercase();
                if (b1 == b'r' && b2 == b'e')
                    || (b1 == b'v' && b2 == b'e')
                    || (b1 == b'l' && b2 == b'l')
                {
                    Some(3)
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(mlen) = matched_len {
                out.push(&text[pos..pos + mlen]);
                pos += mlen;
                continue;
            }
        }

        let mut iter = rest.char_indices();
        let (_, c0) = iter.next().unwrap();
        let c0_len = c0.len_utf8();

        // 2) [^\r\n\p{L}\p{N}]?\p{L}+
        if is_letter(c0) {
            let mut end = c0_len;
            for (i, ch) in iter {
                if is_letter(ch) {
                    end = i + ch.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[pos..pos + end]);
            pos += end;
            continue;
        }
        if c0 != '\r' && c0 != '\n' && !is_number(c0) {
            if let Some((_, c1)) = iter.next() {
                if is_letter(c1) {
                    let mut end = c0_len + c1.len_utf8();
                    for (i, ch) in iter {
                        if is_letter(ch) {
                            end = i + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    out.push(&text[pos..pos + end]);
                    pos += end;
                    continue;
                }
            }
        }

        // 3) \p{N} (single numeric character per chunk in Qwen2)
        if is_number(c0) {
            out.push(&text[pos..pos + c0_len]);
            pos += c0_len;
            continue;
        }

        // 4)  ?[^\s\p{L}\p{N}]+[\r\n]*
        let try_punct = if c0 == ' ' {
            let after = &rest[c0_len..];
            after
                .chars()
                .next()
                .map(|c1| !c1.is_whitespace() && !is_letter(c1) && !is_number(c1))
                .unwrap_or(false)
        } else {
            !c0.is_whitespace() && !is_letter(c0) && !is_number(c0)
        };
        if try_punct {
            let mut end = if c0 == ' ' { c0_len } else { 0 };
            for (i, ch) in rest[end..].char_indices() {
                if !ch.is_whitespace() && !is_letter(ch) && !is_number(ch) {
                    end += ch.len_utf8();
                    let _ = i;
                } else {
                    break;
                }
            }
            for (_, ch) in rest[end..].char_indices() {
                if ch == '\r' || ch == '\n' {
                    end += ch.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[pos..pos + end]);
            pos += end;
            continue;
        }

        // 5) \s*[\r\n]+  (greedy over leading whitespace ending at the last \r or \n in the run)
        if c0.is_whitespace() {
            let mut ws_end = 0usize;
            let mut last_nl_end: Option<usize> = None;
            let mut has_next_non_ws = false;
            let mut prev_ws_start = 0usize;

            for (i, ch) in rest.char_indices() {
                if ch.is_whitespace() {
                    prev_ws_start = i;
                    ws_end = i + ch.len_utf8();
                    if ch == '\r' || ch == '\n' {
                        last_nl_end = Some(ws_end);
                    }
                } else {
                    has_next_non_ws = true;
                    break;
                }
            }

            if let Some(nl_end) = last_nl_end {
                out.push(&text[pos..pos + nl_end]);
                pos += nl_end;
                continue;
            }

            // 6) \s+(?!\S)  (leave the final whitespace char for the next token if >=2 ws before \S)
            if has_next_non_ws && prev_ws_start > 0 {
                out.push(&text[pos..pos + prev_ws_start]);
                pos += prev_ws_start;
                continue;
            }

            // 7) \s+
            out.push(&text[pos..pos + ws_end]);
            pos += ws_end;
            continue;
        }

        // Fallback (unreachable because all chars match one of the branches above)
        out.push(&text[pos..pos + c0_len]);
        pos += c0_len;
    }

    out
}

impl QwenTokenizer {
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        let vocab_path = dir.join("vocab.json");
        let merges_path = dir.join("merges.txt");
        let config_path = dir.join("tokenizer_config.json");

        let vocab_str = fs::read_to_string(&vocab_path)
            .map_err(|e| format!("Failed reading {:?}: {e}", vocab_path))?;
        let vocab_json = parse_json(&vocab_str)?;
        let vocab_obj = vocab_json
            .as_object()
            .ok_or_else(|| "vocab.json root must be object".to_string())?;
        let mut vocab = HashMap::with_capacity(vocab_obj.len());
        for (k, v) in vocab_obj {
            let id = v
                .as_u64()
                .ok_or_else(|| format!("Invalid vocab id for {k:?}"))?;
            vocab.insert(k.clone(), id as u32);
        }

        let merges_str = fs::read_to_string(&merges_path)
            .map_err(|e| format!("Failed reading {:?}: {e}", merges_path))?;
        let mut bpe_ranks = HashMap::new();
        let mut rank = 0usize;
        for line in merges_str.lines() {
            let line = line.trim_end_matches(&['\r', '\n'][..]);
            if line.is_empty() || line.starts_with("#version:") {
                continue;
            }
            if let Some((a, b)) = line.split_once(' ') {
                bpe_ranks.insert((a.to_string(), b.to_string()), rank);
                rank += 1;
            }
        }

        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        let mut pad_token_id = 151643u32;
        if config_path.exists() {
            let cfg_str = fs::read_to_string(&config_path)
                .map_err(|e| format!("Failed reading {:?}: {e}", config_path))?;
            let cfg_json = parse_json(&cfg_str)?;
            if let Some(cfg_obj) = cfg_json.as_object() {
                if let Some(dec) = cfg_obj.get("added_tokens_decoder").and_then(|v| v.as_object()) {
                    for (id_str, info) in dec {
                        if let Ok(id) = id_str.parse::<u32>() {
                            if let Some(content) = info
                                .as_object()
                                .and_then(|m| m.get("content"))
                                .and_then(|v| v.as_str())
                            {
                                special_tokens.push((content.to_string(), id));
                                vocab.entry(content.to_string()).or_insert(id);
                                if content == "<|endoftext|>" {
                                    pad_token_id = id;
                                }
                            }
                        }
                    }
                }
            }
        }
        // Longest special token first for greedy matching
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

        Ok(Self {
            vocab,
            bpe_ranks,
            special_tokens,
            byte_to_char: build_gpt2_byte_to_char(),
            pad_token_id,
        })
    }

    fn bpe_encode_piece(&self, piece_unicode: &str) -> Vec<u32> {
        let mut word: Vec<String> = piece_unicode.chars().map(|c| c.to_string()).collect();
        if word.is_empty() {
            return Vec::new();
        }
        while word.len() > 1 {
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(String, String)> = None;
            for i in 0..(word.len() - 1) {
                let key = (word[i].clone(), word[i + 1].clone());
                if let Some(&r) = self.bpe_ranks.get(&key) {
                    if r < best_rank {
                        best_rank = r;
                        best_pair = Some(key);
                    }
                }
            }
            let Some((first, second)) = best_pair else {
                break;
            };
            let mut new_word = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                    let mut merged = String::with_capacity(first.len() + second.len());
                    merged.push_str(&first);
                    merged.push_str(&second);
                    new_word.push(merged);
                    i += 2;
                } else {
                    new_word.push(word[i].clone());
                    i += 1;
                }
            }
            word = new_word;
        }

        let mut ids = Vec::with_capacity(word.len());
        for tok in word {
            if let Some(&id) = self.vocab.get(&tok) {
                ids.push(id);
            } else {
                // Unknown fallback per char if any
                for ch in tok.chars() {
                    let mut buf = [0u8; 4];
                    let s = ch.encode_utf8(&mut buf);
                    if let Some(&id) = self.vocab.get(s) {
                        ids.push(id);
                    }
                }
            }
        }
        ids
    }

    fn encode_segment(&self, seg: &str, out: &mut Vec<u32>) {
        if seg.is_empty() {
            return;
        }
        let mut cache: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        for chunk in qwen2_pre_tokenize(seg) {
            let mut mapped = String::with_capacity(chunk.len());
            for &b in chunk.as_bytes() {
                mapped.push(self.byte_to_char[b as usize]);
            }
            if let Some(cached) = cache.get(&mapped) {
                out.extend_from_slice(cached);
            } else {
                let ids = self.bpe_encode_piece(&mapped);
                cache.insert(mapped, ids.clone());
                out.extend_from_slice(&ids);
            }
        }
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
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qwen2_pre_tokenize_patterns() {
        let s = "1girl, score_9! I'm  here\n(2026)";
        let parts = qwen2_pre_tokenize(s);
        assert_eq!(
            parts,
            vec!["1", "girl", ",", " score", "_", "9", "!", " I", "'m", " ", " here", "\n", "(", "2", "0", "2", "6", ")"]
        );
    }
}
