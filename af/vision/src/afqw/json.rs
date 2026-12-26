//! Minimal, strict RFC 8259, zero-heap, `#![no_std]` JSON cursor for `AFQW v1`
//! metadata. Rejects `NaN`/`Infinity`, leading zeros, unescaped control bytes,
//! backslash escapes in borrowed identifiers (blocking `\uXXXX` bypasses of
//! `fit_split` / key checks), and nesting deeper than [`MAX_JSON_DEPTH`].

use super::AfqwError;

pub(crate) const MAX_JSON_DEPTH: usize = 16;

pub(crate) struct JsonCursor<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JsonCursor<'a> {
    pub(crate) fn new(raw: &'a [u8]) -> Result<Self, AfqwError> {
        let src = core::str::from_utf8(raw).map_err(|_| AfqwError::InvalidJson("invalid UTF-8"))?;
        Ok(Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            depth: 0,
        })
    }

    #[inline]
    pub(crate) fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    #[inline]
    pub(crate) fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    pub(crate) fn expect_eof(&mut self) -> Result<(), AfqwError> {
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(AfqwError::InvalidJson("trailing bytes after JSON root"));
        }
        Ok(())
    }

    fn expect_byte(&mut self, want: u8, msg: &'static str) -> Result<(), AfqwError> {
        self.skip_ws();
        if self.bytes.get(self.pos).copied() == Some(want) {
            self.pos += 1;
            Ok(())
        } else {
            Err(AfqwError::InvalidJson(msg))
        }
    }

    fn enter(&mut self) -> Result<(), AfqwError> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(AfqwError::InvalidJson("nesting depth exceeded"));
        }
        self.depth += 1;
        Ok(())
    }

    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    /// Parses a JSON string without backslash escapes, returning a borrowed
    /// slice into the validated UTF-8 metadata buffer.
    pub(crate) fn parse_str(&mut self) -> Result<&'a str, AfqwError> {
        self.expect_byte(b'"', "expected string")?;
        let start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'"' {
                let end = self.pos;
                self.pos += 1;
                // Both `start` and `end` sit immediately after/at ASCII `'"'`,
                // so they are guaranteed UTF-8 char boundaries.
                return self
                    .src
                    .get(start..end)
                    .ok_or(AfqwError::InvalidJson("invalid string boundary"));
            }
            if b < 0x20 {
                return Err(AfqwError::InvalidJson("unescaped control byte in string"));
            }
            if b == b'\\' {
                return Err(AfqwError::InvalidJson(
                    "escaped string not permitted in AFQW v1 identifier",
                ));
            }
            self.pos += 1;
        }
        Err(AfqwError::InvalidJson("unterminated string"))
    }

    pub(crate) fn parse_bool(&mut self) -> Result<bool, AfqwError> {
        self.skip_ws();
        let rest = &self.bytes[self.pos..];
        if rest.starts_with(b"true") {
            self.pos += 4;
            Ok(true)
        } else if rest.starts_with(b"false") {
            self.pos += 5;
            Ok(false)
        } else {
            Err(AfqwError::InvalidJson("expected boolean"))
        }
    }

    /// Scans a strict RFC 8259 JSON number token and returns `(slice, is_int)`.
    fn scan_number(&mut self) -> Result<(&'a str, bool), AfqwError> {
        self.skip_ws();
        let start = self.pos;
        if self.bytes.get(self.pos).copied() == Some(b'-') {
            self.pos += 1;
        }
        match self.bytes.get(self.pos).copied() {
            Some(b'0') => {
                self.pos += 1;
                if self.bytes.get(self.pos).is_some_and(|b| b.is_ascii_digit()) {
                    return Err(AfqwError::InvalidJson("leading zero in number"));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while self.bytes.get(self.pos).is_some_and(|b| b.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            _ => return Err(AfqwError::InvalidJson("expected number")),
        }
        let mut is_int = true;
        if self.bytes.get(self.pos).copied() == Some(b'.') {
            is_int = false;
            self.pos += 1;
            if !self.bytes.get(self.pos).is_some_and(|b| b.is_ascii_digit()) {
                return Err(AfqwError::InvalidJson("invalid fraction in number"));
            }
            while self.bytes.get(self.pos).is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos).copied(), Some(b'e' | b'E')) {
            is_int = false;
            self.pos += 1;
            if matches!(self.bytes.get(self.pos).copied(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !self.bytes.get(self.pos).is_some_and(|b| b.is_ascii_digit()) {
                return Err(AfqwError::InvalidJson("invalid exponent in number"));
            }
            while self.bytes.get(self.pos).is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        let tok = self
            .src
            .get(start..self.pos)
            .ok_or(AfqwError::InvalidJson("invalid number boundary"))?;
        Ok((tok, is_int))
    }

    pub(crate) fn parse_u64(&mut self) -> Result<u64, AfqwError> {
        let (tok, is_int) = self.scan_number()?;
        if !is_int || tok.starts_with('-') {
            return Err(AfqwError::InvalidJson("expected non-negative integer"));
        }
        tok.parse::<u64>()
            .map_err(|_| AfqwError::InvalidJson("integer overflow"))
    }

    pub(crate) fn parse_usize(&mut self) -> Result<usize, AfqwError> {
        let v = self.parse_u64()?;
        usize::try_from(v).map_err(|_| AfqwError::InvalidJson("integer exceeds usize"))
    }

    pub(crate) fn parse_f64(&mut self) -> Result<f64, AfqwError> {
        let (tok, _) = self.scan_number()?;
        let v = tok
            .parse::<f64>()
            .map_err(|_| AfqwError::InvalidJson("invalid float"))?;
        if !v.is_finite() {
            return Err(AfqwError::InvalidJson("non-finite float"));
        }
        Ok(v)
    }

    /// Iterates over `"key": value` pairs of a JSON object.
    pub(crate) fn parse_object<F>(&mut self, mut on_field: F) -> Result<(), AfqwError>
    where
        F: FnMut(&mut Self, &'a str) -> Result<(), AfqwError>,
    {
        self.expect_byte(b'{', "expected '{'")?;
        self.enter()?;
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.leave();
            return Ok(());
        }
        loop {
            let key = self.parse_str()?;
            self.expect_byte(b':', "expected ':'")?;
            on_field(self, key)?;
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.leave();
                    return Ok(());
                }
                _ => return Err(AfqwError::InvalidJson("expected ',' or '}'")),
            }
        }
    }

    /// Iterates over elements of a JSON array.
    pub(crate) fn parse_array<F>(&mut self, mut on_elem: F) -> Result<(), AfqwError>
    where
        F: FnMut(&mut Self) -> Result<(), AfqwError>,
    {
        self.expect_byte(b'[', "expected '['")?;
        self.enter()?;
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.leave();
            return Ok(());
        }
        loop {
            on_elem(self)?;
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.leave();
                    return Ok(());
                }
                _ => return Err(AfqwError::InvalidJson("expected ',' or ']'")),
            }
        }
    }
}

/// Marks bit `bit` in `seen`, failing closed on duplicate object keys.
#[inline]
pub(crate) fn mark_seen(seen: &mut u32, bit: u32) -> Result<(), AfqwError> {
    let mask = 1u32 << bit;
    if (*seen & mask) != 0 {
        return Err(AfqwError::InvalidJson("duplicate JSON object key"));
    }
    *seen |= mask;
    Ok(())
}
