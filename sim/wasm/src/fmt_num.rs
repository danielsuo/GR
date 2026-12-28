//! Tiny zero-`flt2dec` fixed-decimal JSON serializer keeping the WASM binary compact and lean.

pub struct JsonBuf(String);

impl JsonBuf {
    pub fn with_capacity(cap: usize) -> Self {
        Self(String::with_capacity(cap))
    }

    pub fn raw(&mut self, s: &str) {
        self.0.push_str(s);
    }

    pub fn boolean(&mut self, v: bool) {
        self.0.push_str(if v { "true" } else { "false" });
    }

    pub fn u64(&mut self, mut n: u64) {
        let mut buf = [0u8; 20];
        let mut i = buf.len();
        loop {
            i -= 1;
            buf[i] = b'0' + (n % 10) as u8;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        for &b in &buf[i..] {
            self.0.push(b as char);
        }
    }

    pub fn fixed(&mut self, val: f64, decimals: u8) {
        if !val.is_finite() {
            self.0.push('0');
            return;
        }
        let scale: u64 = match decimals {
            0 => 1,
            1 => 10,
            2 => 100,
            3 => 1_000,
            _ => 10_000,
        };
        let scaled = (val * (scale as f64)).round();
        let neg = scaled < 0.0;
        let mag = scaled.abs().min(1.0e15) as u64;
        if neg && mag > 0 {
            self.0.push('-');
        }
        self.u64(mag / scale);
        if scale > 1 {
            self.0.push('.');
            let mut rem = mag % scale;
            let mut div = scale / 10;
            while div > 0 {
                self.0.push((b'0' + ((rem / div) % 10) as u8) as char);
                rem %= div;
                div /= 10;
            }
        }
    }

    pub fn kv_u64(&mut self, key: &str, v: u64, first: bool) {
        if !first {
            self.0.push(',');
        }
        self.0.push('"');
        self.0.push_str(key);
        self.0.push_str("\":");
        self.u64(v);
    }

    pub fn kv_fixed(&mut self, key: &str, v: f64, decimals: u8) {
        self.0.push_str(",\"");
        self.0.push_str(key);
        self.0.push_str("\":");
        self.fixed(v, decimals);
    }

    pub fn kv_bool(&mut self, key: &str, v: bool) {
        self.0.push_str(",\"");
        self.0.push_str(key);
        self.0.push_str("\":");
        self.boolean(v);
    }

    pub fn kv_str(&mut self, key: &str, v: &str) {
        self.kv_str_at(key, v, false);
    }

    pub fn kv_str_at(&mut self, key: &str, v: &str, first: bool) {
        if !first {
            self.0.push(',');
        }
        self.0.push('"');
        self.0.push_str(key);
        self.0.push_str("\":\"");
        for ch in v.chars() {
            match ch {
                '"' | '\\' => {
                    self.0.push('\\');
                    self.0.push(ch);
                }
                '\n' => self.0.push_str("\\n"),
                '\r' => self.0.push_str("\\r"),
                '\t' => self.0.push_str("\\t"),
                _ => self.0.push(ch),
            }
        }
        self.0.push('"');
    }

    pub fn finish(self) -> String {
        self.0
    }
}
