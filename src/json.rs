//! Zero-dependency recursive-descent JSON parser.

use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint(v) => Some(*v),
            Self::Int(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            Self::Uint(v) => i64::try_from(*v).ok(),
            _ => None,
        }
    }

    #[inline]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(v) => Some(*v),
            Self::Int(v) => Some(*v as f64),
            Self::Uint(v) => Some(*v as f64),
            _ => None,
        }
    }

    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    #[inline]
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(o) => Some(o),
            _ => None,
        }
    }
}

const MAX_JSON_DEPTH: usize = 128;

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
            depth: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn expect(&mut self, ch: u8) -> Result<(), String> {
        self.skip_ws();
        match self.bytes.get(self.pos).copied() {
            Some(b) if b == ch => {
                self.pos += 1;
                Ok(())
            }
            Some(b) => Err(format!(
                "JSON syntax error at byte {}: expected '{}', found '{}'",
                self.pos, ch as char, b as char
            )),
            None => Err(format!("Unexpected EOF waiting for '{}'", ch as char)),
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => Ok(JsonValue::String(self.parse_string()?)),
            Some(b't') => self.parse_lit(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.parse_lit(b"false", JsonValue::Bool(false)),
            Some(b'n') => self.parse_lit(b"null", JsonValue::Null),
            Some(b) if b == b'-' || b.is_ascii_digit() => self.parse_number(),
            Some(b) => Err(format!("Unexpected byte '{}' at JSON offset {}", b as char, self.pos)),
            None => Err("Unexpected EOF in JSON".to_string()),
        }
    }

    fn parse_lit(&mut self, pat: &[u8], val: JsonValue) -> Result<JsonValue, String> {
        self.skip_ws();
        if self.bytes[self.pos..].starts_with(pat) {
            self.pos += pat.len();
            Ok(val)
        } else {
            Err(format!("Invalid JSON literal at byte {}", self.pos))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("Truncated \\uXXXX escape in JSON string".to_string());
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|e| format!("Invalid UTF-8 in \\u escape: {e}"))?;
        let val = u16::from_str_radix(s, 16)
            .map_err(|_| format!("Invalid hex digits in \\u{s}"))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = String::new();
        let mut chunk_start = self.pos;

        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                if chunk_start < self.pos {
                    let s = std::str::from_utf8(&self.bytes[chunk_start..self.pos])
                        .map_err(|e| format!("Invalid UTF-8 in JSON string: {e}"))?;
                    out.push_str(s);
                }
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                if chunk_start < self.pos {
                    let s = std::str::from_utf8(&self.bytes[chunk_start..self.pos])
                        .map_err(|e| format!("Invalid UTF-8 in JSON string: {e}"))?;
                    out.push_str(s);
                }
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| "Truncated JSON escape".to_string())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.pos + 2 <= self.bytes.len()
                                && self.bytes[self.pos] == b'\\'
                                && self.bytes[self.pos + 1] == b'u'
                            {
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if (0xDC00..=0xDFFF).contains(&low) {
                                    let combined = 0x10000
                                        + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                    let ch = char::from_u32(combined).ok_or_else(|| {
                                        "Invalid UTF-16 surrogate pair in JSON".to_string()
                                    })?;
                                    out.push(ch);
                                } else {
                                    return Err("Invalid low surrogate in JSON \\u escape".to_string());
                                }
                            } else {
                                return Err("Unpaired high surrogate in JSON \\u escape".to_string());
                            }
                        } else {
                            let ch = char::from_u32(code as u32)
                                .ok_or_else(|| "Invalid codepoint in JSON \\u escape".to_string())?;
                            out.push(ch);
                        }
                    }
                    other => {
                        return Err(format!("Invalid JSON escape \\{}", other as char));
                    }
                }
                chunk_start = self.pos;
            } else {
                self.pos += 1;
            }
        }
        Err("Unterminated JSON string".to_string())
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        let mut is_float = false;
        if self.bytes.get(self.pos) == Some(&b'.') {
            is_float = true;
            self.pos += 1;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e') | Some(b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+') | Some(b'-')) {
                self.pos += 1;
            }
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|e| format!("Invalid UTF-8 in number: {e}"))?;
        if is_float {
            let v: f64 = s
                .parse()
                .map_err(|_| format!("Invalid JSON float number: {s}"))?;
            Ok(JsonValue::Float(v))
        } else if s.starts_with('-') {
            if let Ok(v) = s.parse::<i64>() {
                Ok(JsonValue::Int(v))
            } else {
                let v: f64 = s
                    .parse()
                    .map_err(|_| format!("Invalid JSON signed number: {s}"))?;
                Ok(JsonValue::Float(v))
            }
        } else if let Ok(v) = s.parse::<u64>() {
            Ok(JsonValue::Uint(v))
        } else {
            let v: f64 = s
                .parse()
                .map_err(|_| format!("Invalid JSON unsigned number: {s}"))?;
            Ok(JsonValue::Float(v))
        }
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(format!("JSON nesting depth exceeded limit ({MAX_JSON_DEPTH})"));
        }
        self.depth += 1;
        let res = (|| {
            self.expect(b'[')?;
            let mut arr = Vec::new();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(JsonValue::Array(arr));
            }
            loop {
                arr.push(self.parse_value()?);
                match self.peek() {
                    Some(b',') => {
                        self.pos += 1;
                    }
                    Some(b']') => {
                        self.pos += 1;
                        return Ok(JsonValue::Array(arr));
                    }
                    _ => return Err(format!("Expected ',' or ']' at JSON offset {}", self.pos)),
                }
            }
        })();
        self.depth -= 1;
        res
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(format!("JSON nesting depth exceeded limit ({MAX_JSON_DEPTH})"));
        }
        self.depth += 1;
        let res = (|| {
            self.expect(b'{')?;
            let mut map = BTreeMap::new();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(JsonValue::Object(map));
            }
            loop {
                let key = self.parse_string()?;
                self.expect(b':')?;
                let val = self.parse_value()?;
                map.insert(key, val);
                match self.peek() {
                    Some(b',') => {
                        self.pos += 1;
                    }
                    Some(b'}') => {
                        self.pos += 1;
                        return Ok(JsonValue::Object(map));
                    }
                    _ => return Err(format!("Expected ',' or '}}' at JSON offset {}", self.pos)),
                }
            }
        })();
        self.depth -= 1;
        res
    }
}

pub fn parse_json(input: &str) -> Result<JsonValue, String> {
    let mut parser = JsonParser::new(input);
    let val = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!(
            "Trailing characters after JSON at byte {}",
            parser.pos
        ));
    }
    Ok(val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_json_numbers_and_surrogates() {
        let s = r#"{"neg":-12.5,"pos":42,"desc":"line1\n\"q\"\u3064\ud83d\udc95"}"#;
        let v = parse_json(s).expect("parse");
        let obj = v.as_object().expect("obj");
        assert_eq!(obj.get("neg").and_then(|x| x.as_f64()), Some(-12.5));
        assert_eq!(obj.get("pos").and_then(|x| x.as_u64()), Some(42));
        let desc = obj.get("desc").and_then(|x| x.as_str()).expect("desc");
        assert!(desc.contains("line1\n\"q\"つ"));
    }

    #[test]
    fn test_json_depth_limit() {
        let mut deep_arr = "[".repeat(200);
        deep_arr.push_str(&"]".repeat(200));
        assert!(parse_json(&deep_arr).is_err());

        let mut deep_obj = String::new();
        for _ in 0..200 {
            deep_obj.push_str(r#"{"a":"#);
        }
        deep_obj.push('1');
        deep_obj.push_str(&"}".repeat(200));
        assert!(parse_json(&deep_obj).is_err());
    }
}
