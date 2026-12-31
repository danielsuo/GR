//! Zero-teardown USB-C EP0 control protocol (`Path 1A` `2aad:6500` `0xC2`/`0xC0`), UVC Extension
//! Unit fallback (`Path 1B` `2aad:6503` `CS = 0x1C`), branded command builders with fail-closed
//! `I6` ThreadX stack bounds, and the platform-agnostic [`UsbTransport`] trait (`SPEC.md` §3, §8.2).

use serde::{Deserialize, Serialize};

use super::constants::*;
use super::error::{Result, X5Error};

// ---------------------------------------------------------------------------
// Branded, fail-closed command types (`I6`, SPEC.md §3.3.1, §3.3.2, §3.4)
// ---------------------------------------------------------------------------

/// Maximum token count accepted by ThreadX `cmdTokenize` (`VA 0x401ef3cc..0x401ef3d0`:
/// `add r6, r4, #1; cmp r6, #24` rejects when `argc + 1 == 24`, allowing at most `23` tokens).
pub const MAX_CMD_TOKENIZE_ARGC: usize = 23;

/// Maximum byte length of the first token copied by `sscanf(r4, "%s", sp+0x00)` into the 16-byte
/// NUL-terminated stack buffer at `sp+0x00..0x10` in `WiFiMonitor_Dispatch` (`VA 0x406185fc..0x4061862c`).
const MAX_WIFI_MONITOR_TAG_LEN: usize = 15;

/// Maximum payload bytes that may be `memcpy`'d into the zeroed 64-byte stack buffer `param[64]`
/// at `sp+0x10..0x50` in `WiFiMonitor_Dispatch` (`VA 0x40618610..0x406186b4`) while preserving a
/// trailing NUL byte at `param[63]`.
const MAX_WIFI_MONITOR_PARAM_LEN: usize = 63;

/// Exact reimplementation of ThreadX `cmdTokenize` (`VA 0x401ef390..0x401ef4d0`):
/// - skips `isspace` delimiters (`' '`, `'\t'`, `'\n'`, `'\x0b'`, `'\x0c'`, `'\r'`);
/// - enforces `argc <= 23` (`0x401ef3d0`);
/// - strips a leading `"` (`0x22`) or `'` (`0x27`) up to the matching closing quote (`0x401ef3e4:
///   cmp r1, #34; cmpne r1, #39`, no backslash escapes), rejecting unterminated quotes fail-closed;
/// - reads unquoted tokens up to the next `isspace` byte or end-of-string.
fn cmd_tokenize<'a>(cmd: &'a str, channel: &'static str) -> Result<Vec<&'a str>> {
    let is_delim = |b: u8| matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r');
    let bytes = cmd.as_bytes();
    let mut i = 0usize;
    let mut tokens = Vec::new();

    while i < bytes.len() {
        while i < bytes.len() && is_delim(bytes[i]) {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if tokens.len() >= MAX_CMD_TOKENIZE_ARGC {
            return Err(X5Error::InvalidUsbCommand {
                channel,
                reason: format!("command exceeds cmdTokenize {MAX_CMD_TOKENIZE_ARGC}-token limit"),
            });
        }
        let first = bytes[i];
        if first == b'"' || first == b'\'' {
            let start = i + 1;
            let mut end = start;
            while end < bytes.len() && bytes[end] != first {
                end += 1;
            }
            if end >= bytes.len() {
                return Err(X5Error::InvalidUsbCommand {
                    channel,
                    reason: format!("unterminated {} quote in command", first as char),
                });
            }
            tokens.push(&cmd[start..end]);
            // `0x401ef420` NUL-terminates the closing quote and `0x401ef478` skips any following
            // `isspace` bytes (so `"wifi"cmd` produces two tokens `["wifi", "cmd"]`).
            i = end + 1;
        } else {
            let start = i;
            while i < bytes.len() && !is_delim(bytes[i]) {
                i += 1;
            }
            tokens.push(&cmd[start..i]);
        }
    }

    Ok(tokens)
}

/// Check whether `sscanf(param, "%x", &op)` at `VA 0x406181a0` parses hex value `5` from `s`
/// (handles leading signs, `0x`/`0X`, leading zeros, and partial hex prefixes like `"5xyz"`).
fn sscanf_hex_prefix_value(s: &str) -> Option<(u32, bool)> {
    let trimmed = s.trim_start_matches([' ', '\t', '\n', '\x0b', '\x0c', '\r']);
    let (neg, rest) = if let Some(r) = trimmed.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = trimmed.strip_prefix('+') {
        (false, r)
    } else {
        (false, trimmed)
    };
    let (rest, had_0x) =
        if let Some(r) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
            (r, true)
        } else {
            (rest, false)
        };
    let hex_len = rest.bytes().take_while(|b| b.is_ascii_hexdigit()).count();
    if hex_len == 0 {
        // `sscanf("0x", "%x")` matches the leading `"0"`.
        return had_0x.then_some((0, false));
    }
    let full_token = hex_len == rest.len() && !neg;
    let mut val = 0u32;
    for &b in &rest.as_bytes()[..hex_len] {
        let d = match b {
            b'0'..=b'9' => (b - b'0') as u32,
            b'a'..=b'f' => (b - b'a' + 10) as u32,
            b'A'..=b'F' => (b - b'A' + 10) as u32,
            _ => unreachable!(),
        };
        val = match val.checked_mul(16).and_then(|v| v.checked_add(d)) {
            Some(v) => v,
            None => return Some((u32::MAX, false)),
        };
    }
    let signed_val = if neg { val.wrapping_neg() } else { val };
    Some((signed_val, full_token))
}

/// Enforce `cmdTokenize` (`0x401ef390`) syntax and all `WiFiMonitor_Dispatch` (`0x406185f0`,
/// table `0x40c0de48`) stack bounds on every `cmd>` command (`wValue = 0` and UVC `CS = 0x1C`),
/// closing every path to the 16-byte `sp+0x00` tag buffer and 64-byte `param[64]` stack buffer
/// at `sp+0x10` (`SPEC.md` §3.3.1, §3.4, Invariant `I6`).
fn enforce_wifi_monitor_subbounds(cmd: &str, channel: &'static str) -> Result<()> {
    let argv = cmd_tokenize(cmd, channel)?;
    let Some(&first) = argv.first() else {
        return Err(X5Error::InvalidUsbCommand {
            channel,
            reason: "command must contain at least one non-whitespace token".to_string(),
        });
    };
    if first != "wifi" {
        return Ok(());
    }

    // `0x4067d334` reads `argv[1]` unconditionally (`snprintf(r4, 0x80, "%s ", argv[1])`);
    // bare `wifi` (`argc == 1`) passes `argv[1] == NULL`.
    if argv.len() < 2 {
        return Err(X5Error::InvalidUsbCommand {
            channel,
            reason: "bare `wifi` command is forbidden (requires subcommand; argv[1] == NULL)"
                .to_string(),
        });
    }

    // Reconstruct the exact 128-B `r4` buffer built at `0x4067d328..0x4067d368`:
    // `"<argv[1]> <argv[2]> ... <argv[argc-1]> "` (including trailing `' '`).
    let mut r4 = String::with_capacity(cmd.len() + 1);
    for tok in &argv[1..] {
        r4.push_str(tok);
        r4.push(' ');
    }
    if r4.len() >= 128 {
        return Err(X5Error::InvalidUsbCommand {
            channel,
            reason: format!(
                "wifi formatted buffer exceeds 127-byte r4 ceiling ({} B)",
                r4.len()
            ),
        });
    }

    // `0x40618620..0x4061862c`: `sscanf(r4, "%s", sp+0x00)` writes into 16-B buffer before `param[64]`.
    let Some(tag) = r4.split_ascii_whitespace().next() else {
        return Err(X5Error::InvalidUsbCommand {
            channel,
            reason: "wifi subcommand token must not be empty".to_string(),
        });
    };
    if tag.len() > MAX_WIFI_MONITOR_TAG_LEN {
        return Err(X5Error::InvalidUsbCommand {
            channel,
            reason: format!(
                "wifi subcommand tag {:?} exceeds {MAX_WIFI_MONITOR_TAG_LEN}-byte sp+0x00 buffer ({} B)",
                tag,
                tag.len()
            ),
        });
    }

    // Dispatch table `0x40c0de48` has exactly 3 named entries (`"linux"`, `"ipctest"`, `"btgp"`)
    // plus the NULL catch-all (`WiFiMonitor_PassToLinux` @ `0x406184b0`), which also handles `"cmd"`.
    match tag {
        "cmd" => {
            if argv[1] != "cmd" || argv.len() != 3 {
                return Err(X5Error::InvalidUsbCommand {
                    channel,
                    reason:
                        "wifi cmd requires exactly one 1..=58 byte shell argument (argv.len() == 3)"
                            .to_string(),
                });
            }
            let _ = LinuxCmd::new(argv[2])?;
            debug_assert!(r4.len() <= MAX_WIFI_MONITOR_PARAM_LEN);
        }
        "linux" | "ipctest" | "btgp" => {
            if argv[1] != tag {
                return Err(X5Error::InvalidUsbCommand {
                    channel,
                    reason: format!("wifi {tag} subcommand must not embed whitespace in argv[1]"),
                });
            }
            // `0x40618660..0x40618684`: `r2 = strlen(r4) - 2 - strlen(tag)`; when `r2 > 0`,
            // copies `param = &r4[tag.len() + 1 .. r4.len() - 1]` into `param[64]`.
            let param = if r4.len() > tag.len() + 2 {
                &r4[tag.len() + 1..r4.len() - 1]
            } else {
                ""
            };
            if param.len() > MAX_WIFI_MONITOR_PARAM_LEN {
                return Err(X5Error::InvalidUsbCommand {
                    channel,
                    reason: format!(
                        "wifi {tag} payload exceeds {MAX_WIFI_MONITOR_PARAM_LEN}-byte param[64] ceiling ({} B)",
                        param.len()
                    ),
                });
            }
            if tag == "linux" {
                let first_param_tok = param.split_ascii_whitespace().next().unwrap_or("");
                if let Some((5, full_hex)) = sscanf_hex_prefix_value(first_param_tok) {
                    if !full_hex || argv.len() != 4 || argv[2] != first_param_tok {
                        return Err(X5Error::InvalidUsbCommand {
                            channel,
                            reason: "wifi linux 5 requires clean hex opcode and exactly one 1..=61 byte path token (argv.len() == 4)"
                                .to_string(),
                        });
                    }
                    let _ = Linux5Token::new(argv[3])?;
                }
            }
        }
        _ => {
            // Catch-all (`0x406186a0..0x406186b4`): `memcpy(sp+0x10, r4, strlen(r4))` copies all
            // `r4.len()` bytes (including trailing `' '`) into `param[64]`.
            let total_r4 = r4.len();
            if total_r4 > MAX_WIFI_MONITOR_PARAM_LEN {
                return Err(X5Error::InvalidUsbCommand {
                    channel,
                    reason: format!(
                        "wifi catch-all payload exceeds {MAX_WIFI_MONITOR_PARAM_LEN}-byte param[64] ceiling ({total_r4} B)"
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Validated ThreadX `cmd>` command (`0xC2` `wValue = 0`, `1 <= L <= 127`, printable ASCII, no NUL).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThreadxCmd(String);

impl ThreadxCmd {
    /// Validate a ThreadX `cmd>` command string against `SPEC.md` §3.3.1 & `I6`.
    pub fn new(cmd: impl Into<String>) -> Result<Self> {
        let s = cmd.into();
        let len = s.len();
        if len == 0 || len > MAX_THREADX_CMD_LEN {
            return Err(X5Error::InvalidUsbCommand {
                channel: "wValue=0 (cmd>)",
                reason: format!("length {len} outside allowed 1..={MAX_THREADX_CMD_LEN} bytes"),
            });
        }
        if let Some(bad) = s.bytes().find(|&b| !(0x20..=0x7E).contains(&b)) {
            return Err(X5Error::InvalidUsbCommand {
                channel: "wValue=0 (cmd>)",
                reason: format!("forbidden byte 0x{bad:02x} (only printable ASCII 0x20..=0x7e)"),
            });
        }
        enforce_wifi_monitor_subbounds(&s, "wValue=0 (cmd>)")?;
        Ok(Self(s))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Frame the EP0 Vendor OUT (`0x40`, `bRequest = 0xC2`, `wValue = 0`, `wIndex = 0x100D`)
    /// packet with 64-byte zero prefix and raw ASCII body (no trailing NUL).
    pub fn to_ep0_transfer(&self) -> Ep0OutTransfer {
        Ep0OutTransfer::build(EP0_W_VALUE_THREADX, self.0.as_bytes())
    }
}

/// Validated Linux `uid=0` shell command (`0xC2` `wValue = 1` / `wifi cmd`, `1 <= L <= 58`,
/// printable ASCII, no `"` / `\0` / `\r` / `\n`, `I6` stack-safety guard for `VA 0x406185f0`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinuxCmd(String);

impl LinuxCmd {
    /// Validate a `wValue = 1` (`wifi cmd`) shell command against `SPEC.md` §3.3.1 & `I6`.
    pub fn new(sh_cmd: impl Into<String>) -> Result<Self> {
        let s = sh_cmd.into();
        let len = s.len();
        if len == 0 || len > MAX_LINUX_CMD_LEN {
            return Err(X5Error::InvalidUsbCommand {
                channel: "wValue=1 (wifi cmd)",
                reason: format!(
                    "length {len} outside allowed 1..={MAX_LINUX_CMD_LEN} bytes (64-B param[64] ceiling)"
                ),
            });
        }
        for b in s.bytes() {
            if b == b'"' {
                return Err(X5Error::InvalidUsbCommand {
                    channel: "wValue=1 (wifi cmd)",
                    reason: "double quote '\"' is forbidden (wrapped as wifi cmd \"<sh>\")"
                        .to_string(),
                });
            }
            if !(0x20..=0x7E).contains(&b) {
                return Err(X5Error::InvalidUsbCommand {
                    channel: "wValue=1 (wifi cmd)",
                    reason: format!(
                        "forbidden byte 0x{b:02x} (only printable ASCII 0x20..=0x7e without '\"')"
                    ),
                });
            }
        }
        debug_assert!(s.len() + 5 <= 63);
        Ok(Self(s))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Frame the EP0 Vendor OUT (`0x40`, `bRequest = 0xC2`, `wValue = 1`, `wIndex = 0x100D`)
    /// packet with 64-byte zero prefix and raw ASCII body (no trailing NUL, `wLength = 64 + L`).
    pub fn to_ep0_transfer(&self) -> Ep0OutTransfer {
        Ep0OutTransfer::build(EP0_W_VALUE_LINUX, self.0.as_bytes())
    }
}

/// Validated whitespace-free token for Linux `root` bridge #2 (`wifi linux 5 <tok>`,
/// `1 <= len(tok) <= 61`, `/usr/bin/systemipcd`, `SPEC.md` §3.4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Linux5Token(String);

impl Linux5Token {
    pub fn new(token: impl Into<String>) -> Result<Self> {
        let s = token.into();
        let len = s.len();
        if len == 0 || len > MAX_LINUX5_TOKEN_LEN {
            return Err(X5Error::InvalidUsbCommand {
                channel: "wifi linux 5",
                reason: format!(
                    "token length {len} outside allowed 1..={MAX_LINUX5_TOKEN_LEN} bytes"
                ),
            });
        }
        if let Some(bad) = s.bytes().find(|&b| !(0x21..=0x7E).contains(&b)) {
            return Err(X5Error::InvalidUsbCommand {
                channel: "wifi linux 5",
                reason: format!(
                    "forbidden whitespace/control/non-ASCII byte 0x{bad:02x} (sscanf(\"%x %s \"))"
                ),
            });
        }
        debug_assert!(s.len() + 2 <= 63);
        Ok(Self(s))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Wrap into its canonical `wValue = 0` `ThreadxCmd` (`"wifi linux 5 <tok>"`, `14..=74` B).
    pub fn to_threadx_cmd(&self) -> ThreadxCmd {
        ThreadxCmd(format!("wifi linux 5 {}", self.0))
    }
}

/// Validated Path 1B UVC Extension Unit command (`CS = 0x1C`, `1 <= L <= 120`, `SPEC.md` §3.3.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UvcCmd(String);

impl UvcCmd {
    pub fn new(cmd: impl Into<String>) -> Result<Self> {
        let s = cmd.into();
        let len = s.len();
        if len == 0 || len > MAX_UVC_CMD_LEN {
            return Err(X5Error::InvalidUsbCommand {
                channel: "UVC CS=0x1C",
                reason: format!("length {len} outside allowed 1..={MAX_UVC_CMD_LEN} bytes"),
            });
        }
        if let Some(bad) = s.bytes().find(|&b| !(0x20..=0x7E).contains(&b)) {
            return Err(X5Error::InvalidUsbCommand {
                channel: "UVC CS=0x1C",
                reason: format!("forbidden byte 0x{bad:02x}"),
            });
        }
        enforce_wifi_monitor_subbounds(&s, "UVC CS=0x1C")?;
        Ok(Self(s))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Encode `[0x03, 0xFF, 0x00, 0x00] || cmd_ascii || [0x00]` for UVC `SET_CUR` on `CS = 0x1C`.
    pub fn to_xu_payload(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(UVC_FWD_CMD_PREFIX.len() + self.0.len() + 1);
        out.extend_from_slice(&UVC_FWD_CMD_PREFIX);
        out.extend_from_slice(self.0.as_bytes());
        out.push(0x00);
        out
    }
}

// ---------------------------------------------------------------------------
// EP0 Vendor OUT (`0xC2`) & Vendor IN (`0xC0`/`0x0049` `g_dbg`) wire frames
// ---------------------------------------------------------------------------

/// Sealed EP0 Vendor OUT control transfer (`bmRequestType=0x40, bRequest=0xC2, wIndex=0x100D`).
///
/// Constructible only from [`ThreadxCmd`] or [`LinuxCmd`], guaranteeing `I6` bounds and no NULs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ep0OutTransfer {
    bm_request_type: u8,
    b_request: u8,
    w_value: u16,
    w_index: u16,
    data: Vec<u8>,
}

impl Ep0OutTransfer {
    fn build(w_value: u16, ascii_body: &[u8]) -> Self {
        let mut data = vec![0u8; EP0_DBG_HEADER_LEN + ascii_body.len()];
        data[EP0_DBG_HEADER_LEN..].copy_from_slice(ascii_body);
        Self {
            bm_request_type: EP0_BM_REQ_VENDOR_OUT,
            b_request: EP0_B_REQ_DBG_MSG,
            w_value,
            w_index: EP0_W_INDEX_DBG_MSG,
            data,
        }
    }

    pub const fn bm_request_type(&self) -> u8 {
        self.bm_request_type
    }

    pub const fn b_request(&self) -> u8 {
        self.b_request
    }

    pub const fn w_value(&self) -> u16 {
        self.w_value
    }

    pub const fn w_index(&self) -> u16 {
        self.w_index
    }

    pub fn w_length(&self) -> u16 {
        self.data.len() as u16
    }

    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Raw ASCII command suffix (`data[64..]`, no trailing NUL).
    pub fn command_bytes(&self) -> &[u8] {
        &self.data[EP0_DBG_HEADER_LEN..]
    }
}

/// EP0 Vendor IN control transfer for `1,024`-byte `g_dbg` readback (`0xC0`, `wIndex = 0x0049`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ep0InRequest {
    bm_request_type: u8,
    b_request: u8,
    w_value: u16,
    w_index: u16,
    w_length: u16,
}

impl Ep0InRequest {
    /// Canonical `Ven_MftClbtRead` request reading `1,024` bytes of `g_dbg` (`0x40f12590`).
    pub const fn g_dbg_poll() -> Self {
        Self {
            bm_request_type: EP0_BM_REQ_VENDOR_IN,
            b_request: EP0_B_REQ_CLBT_READ,
            w_value: EP0_W_VALUE_CLBT_READ,
            w_index: EP0_W_INDEX_G_DBG,
            w_length: EP0_G_DBG_LEN as u16,
        }
    }

    pub const fn bm_request_type(&self) -> u8 {
        self.bm_request_type
    }

    pub const fn b_request(&self) -> u8 {
        self.b_request
    }

    pub const fn w_value(&self) -> u16 {
        self.w_value
    }

    pub const fn w_index(&self) -> u16 {
        self.w_index
    }

    pub const fn w_length(&self) -> u16 {
        self.w_length
    }
}

/// Decoded completion state of `g_dbg` (`0x40f12590..0x40f1298f`, `SPEC.md` §3.3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GDbgCompletion {
    /// Command still queued or running (`status == 0`, or `input_len > 0` before `HCEDebugMsg` clear).
    Pending,
    /// Race-free completion: `input_len == 0 && status == 1`.
    Complete,
    /// Rejected by `HCEDebugMsg` (`status == 2`: trailing/embedded NUL or length mismatch).
    ErrorLengthOrNul,
    /// Rejected by `HCEDebugMsg` (`status == 5`: unsupported `wValue`).
    ErrorBadWValue,
    /// Unexpected non-zero status code.
    ErrorUnexpected(u32),
}

/// Parsed `1,024`-byte `g_dbg` completion snapshot from EP0 `0xC0`/`0x0049`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GDbgStatus {
    pub msg: u32,
    pub para: u32,
    pub input_len: u32,
    pub status: u32,
}

impl GDbgStatus {
    /// Parse a mandatory `1,024`-byte `g_dbg` buffer returned by `Ven_MftClbtRead`.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        if buf.len() != EP0_G_DBG_LEN {
            return Err(X5Error::UsbEp0ShortRead { actual: buf.len() });
        }
        let u32_at = |o: usize| u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        Ok(Self {
            msg: u32_at(G_DBG_MSG_OFFSET),
            para: u32_at(G_DBG_PARA_OFFSET),
            input_len: u32_at(G_DBG_INPUTLEN_OFFSET),
            status: u32_at(G_DBG_STATUS_OFFSET),
        })
    }

    /// Evaluate the race-free completion predicate `(Inputlen == 0 && status == 1)` (`§3.3.1`).
    pub const fn completion(&self) -> GDbgCompletion {
        match self.status {
            G_DBG_STATUS_PENDING => GDbgCompletion::Pending,
            G_DBG_STATUS_COMPLETE if self.input_len == 0 => GDbgCompletion::Complete,
            G_DBG_STATUS_COMPLETE => GDbgCompletion::Pending,
            G_DBG_STATUS_LEN_ERROR => GDbgCompletion::ErrorLengthOrNul,
            G_DBG_STATUS_BAD_WVALUE => GDbgCompletion::ErrorBadWValue,
            other => GDbgCompletion::ErrorUnexpected(other),
        }
    }
}

// ---------------------------------------------------------------------------
// Verified command builders (`SPEC.md` §3.4, §4.1–§4.3)
// ---------------------------------------------------------------------------

fn validate_vfs_path(path: &str, allowed_drives: &[u8], channel: &'static str) -> Result<()> {
    let bytes = path.as_bytes();
    if bytes.len() < 4 || bytes[1] != b':' || bytes[2] != b'\\' {
        return Err(X5Error::InvalidUsbCommand {
            channel,
            reason: format!("VFS path {path:?} must begin with '<DRIVE>:\\'"),
        });
    }
    if !allowed_drives.contains(&bytes[0]) {
        return Err(X5Error::InvalidUsbCommand {
            channel,
            reason: format!(
                "VFS drive '{}:' not permitted for this operation",
                bytes[0] as char
            ),
        });
    }
    if path.contains("..")
        || bytes
            .iter()
            .any(|&b| !(0x21..=0x7E).contains(&b) || b == b'"')
    {
        return Err(X5Error::InvalidUsbCommand {
            channel,
            reason: format!("VFS path {path:?} contains forbidden characters or '..'"),
        });
    }
    Ok(())
}

/// Tier 0: `raw 1` (enable) or `raw 0` (disable) live `DSCFxxxx.RAW` sidecars in RAM (`0` NAND writes).
pub fn cmd_raw(enable: bool) -> ThreadxCmd {
    ThreadxCmd(if enable { "raw 1" } else { "raw 0" }.to_string())
}

/// Tier 0 smoke test: enter still capture mode (`SP5K_MODE_STILL_SNAP = 0x21`).
pub fn cmd_mode_still_snap() -> ThreadxCmd {
    ThreadxCmd("mode 0x21".to_string())
}

/// Tier 0 smoke test: trigger still capture from `Clbt` via `snap cap` (`0x40df96e8[1]` ->
/// `0x4030aaa8`; bare `snap` returns immediately when `argc_sub == 0`). Note: `snap cap` changes
/// the ThreadX CWD to `D:\DCIM\100MEDIA`, so all subsequent VFS commands use explicit drive paths.
pub fn cmd_snap() -> ThreadxCmd {
    ThreadxCmd("snap cap".to_string())
}

/// Tier 1 read-only VFS backup: `copy <A:\...|B:\...> <D:\...>` (structurally forbids writing `A:`/`B:`).
pub fn cmd_copy_to_sd(src_vfs: &str, dst_sd_vfs: &str) -> Result<ThreadxCmd> {
    validate_vfs_path(src_vfs, b"AB", "cmd> copy (backup)")?;
    validate_vfs_path(dst_sd_vfs, b"D", "cmd> copy (backup)")?;
    ThreadxCmd::new(format!("copy {src_vfs} {dst_sd_vfs}"))
}

/// Post-recovery VFS calibration restore: `copy <D:\X5_BACKUP\...> <A:\...|B:\...>` (`§5.5`).
pub fn cmd_copy_from_sd_backup(src_sd_vfs: &str, dst_vfs: &str) -> Result<ThreadxCmd> {
    validate_vfs_path(src_sd_vfs, b"D", "cmd> copy (restore)")?;
    if !src_sd_vfs.starts_with(r"D:\X5_BACKUP\VFS\") {
        return Err(X5Error::InvalidUsbCommand {
            channel: "cmd> copy (restore)",
            reason: "restore source must reside under D:\\X5_BACKUP\\VFS\\".to_string(),
        });
    }
    validate_vfs_path(dst_vfs, b"AB", "cmd> copy (restore)")?;
    ThreadxCmd::new(format!("copy {src_sd_vfs} {dst_vfs}"))
}

/// Tier 1: inspect NAND reserve headers (`rsvhdr`).
pub fn cmd_rsvhdr() -> ThreadxCmd {
    ThreadxCmd("rsvhdr".to_string())
}

/// Tier 1 / Path 2A verify: `rsvfwr 0x<scratch_va> 0x<size>` into unallocated high DRAM.
pub fn cmd_rsvfwr(scratch_va: u32, size: u32) -> Result<ThreadxCmd> {
    // Must stay clear of live `DRAM CODE` + `.bss` image and remain 4-byte aligned in `0x40000000..0x60000000`.
    if !scratch_va.is_multiple_of(4)
        || !(0x4200_0000..0x5F00_0000).contains(&scratch_va)
        || size == 0
    {
        return Err(X5Error::InvalidUsbCommand {
            channel: "cmd> rsvfwr",
            reason: format!(
                "scratch VA 0x{scratch_va:08x} (size 0x{size:x}) outside safe high-DRAM window"
            ),
        });
    }
    let end = scratch_va
        .checked_add(size)
        .ok_or_else(|| X5Error::InvalidUsbCommand {
            channel: "cmd> rsvfwr",
            reason: "scratch VA + size overflow".to_string(),
        })?;
    if end > 0x6000_0000 {
        return Err(X5Error::InvalidUsbCommand {
            channel: "cmd> rsvfwr",
            reason: format!("scratch end 0x{end:08x} exceeds 512 MiB DRAM ceiling"),
        });
    }
    ThreadxCmd::new(format!("rsvfwr 0x{scratch_va:08x} 0x{size:07x}"))
}

/// Tier 1 / Path 2A verify: `write <D:\...> 0x<addr> 0x<size>` to SD card.
pub fn cmd_write_sd(dst_sd_vfs: &str, addr: u32, size: u32) -> Result<ThreadxCmd> {
    validate_vfs_path(dst_sd_vfs, b"D", "cmd> write")?;
    if addr < DRAM_LOAD_BASE_VA || size == 0 {
        return Err(X5Error::InvalidUsbCommand {
            channel: "cmd> write",
            reason: format!("invalid DRAM range 0x{addr:08x} len 0x{size:x}"),
        });
    }
    ThreadxCmd::new(format!("write {dst_sd_vfs} 0x{addr:08x} 0x{size:07x}"))
}

/// Tier 2 Path 2B: 32-bit RAM write `w l 0x<addr> 0x<value>` (mandatory `l` width token, §3.4).
pub fn cmd_write_u32(va: u32, word: u32) -> Result<ThreadxCmd> {
    if !va.is_multiple_of(4) || !(DRAM_LOAD_BASE_VA..DRAM_LOAD_END_VA).contains(&va) {
        return Err(X5Error::InvalidUsbCommand {
            channel: "cmd> w l",
            reason: format!("VA 0x{va:08x} must be 4-byte aligned within DRAM CODE"),
        });
    }
    ThreadxCmd::new(format!("w l 0x{va:08x} 0x{word:08x}"))
}

/// Tier 2 Path 2B: clean D-cache lines `dcachewb 0x<addr> 0x<size>` to PoU/DRAM (`§3.4, §4.3.3`).
///
/// Note: `dcachewb` (`0x402fad00: cmn r4, #0xc0000000; bhi`) requires `va > 0x40000000` strictly
/// and rejects `va == 0x40000000`.
pub fn cmd_dcachewb(va: u32, size: u32) -> Result<ThreadxCmd> {
    let end = va.checked_add(size);
    if !va.is_multiple_of(0x20)
        || va <= DRAM_LOAD_BASE_VA
        || va >= DRAM_LOAD_END_VA
        || size == 0
        || end.is_none_or(|e| e > DRAM_LOAD_END_VA)
    {
        return Err(X5Error::InvalidUsbCommand {
            channel: "cmd> dcachewb",
            reason: format!("cache-line VA 0x{va:08x} (size 0x{size:x}) invalid"),
        });
    }
    ThreadxCmd::new(format!("dcachewb 0x{va:08x} 0x{size:x}"))
}

/// Tier 2 Path 2A: `rsvfww <D:\...>` writing unsigned `14,910,464`-B `DRAM CODE` into `FW1`.
pub fn cmd_rsvfww(src_sd_vfs: &str) -> Result<ThreadxCmd> {
    validate_vfs_path(src_sd_vfs, b"D", "cmd> rsvfww")?;
    ThreadxCmd::new(format!("rsvfww {src_sd_vfs}"))
}

/// Tier 1: boot companion Linux 3.18.11 core and initialize DualOS `cpucomm` (`wifi linux 1`).
pub fn cmd_wifi_linux_boot() -> ThreadxCmd {
    ThreadxCmd("wifi linux 1".to_string())
}

/// Linux `root` bridge #2: `wifi linux 5 <tok>` via `/usr/bin/systemipcd` (`1 <= len(tok) <= 61`).
pub fn cmd_wifi_linux5(token: &str) -> Result<ThreadxCmd> {
    Ok(Linux5Token::new(token)?.to_threadx_cmd())
}

/// Path 1B: switch USB controller into UVC `PCCAM` (`2aad:6503`) mode (`clbt usb 1`).
pub fn cmd_clbt_usb_pccam() -> ThreadxCmd {
    ThreadxCmd("clbt usb 1".to_string())
}

/// Mandatory two-packet Linux `/media/diskd` mount sequence (`21` B and `56` B, both `<= 58` B, §3.4).
pub fn linux_mount_diskd_cmds() -> [LinuxCmd; 2] {
    [
        LinuxCmd::new("mkdir -p /media/diskd").expect("static 21-B command"),
        LinuxCmd::new("/usr/sbin/ampmount -o direct_rw -o disk=D /media/diskd &")
            .expect("static 56-B command"),
    ]
}

/// Tier 1 Linux read-only MTD backup invocation (`37` B `<= 58` B, `wValue = 1`, §4.2 & §8.4).
pub fn linux_run_mtd_backup_cmd() -> LinuxCmd {
    LinuxCmd::new("sh /media/diskd/X5_BACKUP/dump_mtd.sh").expect("static 37-B command")
}

/// Tier 1 Linux backup invocation over bridge #2 (`wifi linux 5`, token `37` B `<= 61` B, §3.4).
pub fn linux5_run_mtd_backup_token() -> Linux5Token {
    Linux5Token::new("sh</media/diskd/X5_BACKUP/dump_mtd.sh").expect("static 37-B token")
}

/// Exact five Path 2B volatile RAM-stub + D-cache-clean commands (`SPEC.md` §4.3.3):
///
/// 1. `w l 0x40583fc0 0xe3a00000` (`VerifyOtaFw+0: mov r0, #0`)
/// 2. `w l 0x40583fc4 0xe12fff1e` (`VerifyOtaFw+4: bx lr`)
/// 3. `dcachewb 0x40583fc0 0x40`
/// 4. `w l 0x4048622c 0xe1a00000` (`SetupMenuVersionUpCheck: bls -> nop`)
/// 5. `dcachewb 0x40486220 0x40`
///
/// Cold-boot I-cache gate (`XHF1-01`): stock `cmd>` exposes `dcachewb` (`0x402facb8`) and
/// `dcacheinv` (`0x402fab74`) only — there is no I-cache invalidate command in stock `cmd>`.
/// Path 2B therefore requires a fresh cold boot without opening `MENU -> FIRMWARE` first so
/// `0x40583fc0` and `0x4048622c` are not warm in L1 I-cache (otherwise stock `VerifyOtaFw`
/// rejects unsigned `FPUPDATE.DAT` with 0 NAND writes; cold-reboot and retry).
pub fn path_2b_ram_stub_cmds() -> [ThreadxCmd; 5] {
    [
        cmd_write_u32(VERIFY_OTA_FW_VA, VERIFY_OTA_FW_STUB_WORD0).expect("static valid VA"),
        cmd_write_u32(VERIFY_OTA_FW_RET_VA, VERIFY_OTA_FW_STUB_WORD1).expect("static valid VA"),
        cmd_dcachewb(VERIFY_OTA_FW_CACHE_BASE, CACHE_LINE_CLEAN_SIZE).expect("static valid VA"),
        cmd_write_u32(SETUP_VERSION_GATE_VA, SETUP_VERSION_GATE_NOP_WORD).expect("static valid VA"),
        cmd_dcachewb(SETUP_VERSION_GATE_CACHE_BASE, CACHE_LINE_CLEAN_SIZE)
            .expect("static valid VA"),
    ]
}

// ---------------------------------------------------------------------------
// Platform-agnostic `UsbTransport` trait & serialized `CommandSession`
// ---------------------------------------------------------------------------

/// Enumerated camera USB operating mode (`SPEC.md` §3.3, §8.2.1, §8.3.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UsbCameraMode {
    /// `2aad:6500` `SP5K_USB_MODE_APITEST` (Path 1A primary, vendor class `0xFF`).
    ApiTest,
    /// `2aad:6503` `SP5K_USB_MODE_PCCAM` (Path 1B fallback, UVC IAD `ef/02/01`).
    PcCam,
}

impl UsbCameraMode {
    pub const fn from_vid_pid(vid: u16, pid: u16) -> Option<Self> {
        match (vid, pid) {
            (USB_VID_ICATCH, USB_PID_APITEST) => Some(Self::ApiTest),
            (USB_VID_ICATCH, USB_PID_PCCAM) => Some(Self::PcCam),
            _ => None,
        }
    }
}

/// Non-PII USB identity descriptor for a connected X half in service mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsbDeviceInfo {
    pub vendor_id: u16,
    pub product_id: u16,
    pub mode: UsbCameraMode,
}

/// Polling cadence and timeout policy for EP0 `0xC0`/`0x0049` `g_dbg` completion checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PollPolicy {
    pub poll_interval_ms: u32,
    pub max_polls: u32,
}

impl PollPolicy {
    /// Fast interactive commands (`raw 1`, `w l`, `dcachewb`, `copy` of small files): ~5 s ceiling.
    pub const DEFAULT: Self = Self {
        poll_interval_ms: 10,
        max_polls: 500,
    };

    /// Heavy storage/NAND commands (`rsvfwr`, `write` 14.9 MiB, `rsvfww`, MTD dump): ~120 s ceiling.
    pub const LONG_IO: Self = Self {
        poll_interval_ms: 50,
        max_polls: 2_400,
    };
}

impl Default for PollPolicy {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Narrow, mockable USB control-transfer seam shared by `fujifilm-x-half-cli` (`rusb`), `fujifilm-x-half-wasm` (WebUSB),
/// and deterministic unit tests (`SPEC.md` §8.1).
pub trait UsbTransport {
    /// Return the connected camera's VID/PID and USB mode.
    fn device_info(&self) -> Result<UsbDeviceInfo>;

    /// Execute a Path 1A EP0 Vendor OUT (`0x40`, `0xC2`, `wIndex = 0x100D`) transfer.
    fn control_out(&mut self, transfer: &Ep0OutTransfer) -> Result<()>;

    /// Execute a Path 1A EP0 Vendor IN (`0xC0`, `0xC0`, `wIndex = 0x0049`, `1024` B) transfer.
    fn control_in(&mut self, request: &Ep0InRequest) -> Result<Vec<u8>>;

    /// Execute a Path 1B UVC Extension Unit `SET_CUR` transfer (e.g. `CS = 0x1C`).
    fn uvc_xu_set_cur(&mut self, selector: u8, payload: &[u8]) -> Result<()> {
        let _ = (selector, payload);
        Err(X5Error::UsbIo(
            "UVC Extension Unit SET_CUR is not supported by this transport".to_string(),
        ))
    }

    /// Sleep for `ms` milliseconds (implemented via OS sleep on native, timer promise on WASM,
    /// and logical clock increment in unit tests).
    fn sleep_ms(&mut self, ms: u32);
}

/// Serialized command executor enforcing `2aad:6500` identity and synchronous `0xC2 -> 0xC0`
/// `(Inputlen == 0 && status == 1)` completion gating on every command (`I6`, `G8`).
pub struct CommandSession<'a, T: UsbTransport> {
    transport: &'a mut T,
    commands_acked: u32,
}

impl<'a, T: UsbTransport> CommandSession<'a, T> {
    /// Open a Path 1A (`2aad:6500` APITEST) command session.
    pub fn open_apitest(transport: &'a mut T) -> Result<Self> {
        let info = transport.device_info()?;
        if info.vendor_id != USB_VID_ICATCH
            || info.product_id != USB_PID_APITEST
            || info.mode != UsbCameraMode::ApiTest
        {
            return Err(X5Error::UsbWrongDevice {
                vid: info.vendor_id,
                pid: info.product_id,
                expected: "2aad:6500 (SP5K_USB_MODE_APITEST)",
            });
        }
        Ok(Self {
            transport,
            commands_acked: 0,
        })
    }

    pub const fn commands_acked(&self) -> u32 {
        self.commands_acked
    }

    pub fn sleep_ms(&mut self, ms: u32) {
        self.transport.sleep_ms(ms);
    }

    /// Submit one validated ThreadX `cmd>` command (`wValue = 0`) and block until `g_dbg` reports
    /// `(Inputlen == 0 && status == 1)`.
    pub fn exec_threadx(&mut self, cmd: &ThreadxCmd, policy: PollPolicy) -> Result<GDbgStatus> {
        let pkt = cmd.to_ep0_transfer();
        self.submit_and_poll(&pkt, policy)
    }

    /// Submit one validated Linux `root` command (`wValue = 1`, `1 <= L <= 58`) and block until
    /// `g_dbg` reports `(Inputlen == 0 && status == 1)`.
    pub fn exec_linux(&mut self, cmd: &LinuxCmd, policy: PollPolicy) -> Result<GDbgStatus> {
        let pkt = cmd.to_ep0_transfer();
        self.submit_and_poll(&pkt, policy)
    }

    fn submit_and_poll(
        &mut self,
        transfer: &Ep0OutTransfer,
        policy: PollPolicy,
    ) -> Result<GDbgStatus> {
        let max_polls = policy.max_polls.max(1);
        self.transport.control_out(transfer)?;
        let poll_req = Ep0InRequest::g_dbg_poll();
        let mut last = GDbgStatus {
            msg: 0,
            para: 0,
            input_len: 0,
            status: 0,
        };
        for attempt in 0..max_polls {
            let buf = self.transport.control_in(&poll_req)?;
            let st = GDbgStatus::parse(&buf)?;
            last = st;
            match st.completion() {
                GDbgCompletion::Complete => {
                    self.commands_acked += 1;
                    return Ok(st);
                }
                GDbgCompletion::Pending => {
                    if attempt + 1 < max_polls && policy.poll_interval_ms > 0 {
                        self.transport.sleep_ms(policy.poll_interval_ms);
                    }
                }
                GDbgCompletion::ErrorLengthOrNul => return Err(X5Error::UsbEp0Status2),
                GDbgCompletion::ErrorBadWValue => return Err(X5Error::UsbEp0Status5),
                GDbgCompletion::ErrorUnexpected(code) => {
                    return Err(X5Error::UsbEp0UnexpectedStatus {
                        status: code,
                        input_len: st.input_len,
                    });
                }
            }
        }
        Err(X5Error::UsbTimeout {
            polls: max_polls,
            last_status: last.status,
            last_input_len: last.input_len,
        })
    }
}

/// Submit one validated command over Path 1B UVC Extension Unit (`2aad:6503`, `CS = 0x1C`).
pub fn exec_uvc_command<T: UsbTransport>(transport: &mut T, cmd: &UvcCmd) -> Result<()> {
    let info = transport.device_info()?;
    if info.vendor_id != USB_VID_ICATCH
        || info.product_id != USB_PID_PCCAM
        || info.mode != UsbCameraMode::PcCam
    {
        return Err(X5Error::UsbWrongDevice {
            vid: info.vendor_id,
            pid: info.product_id,
            expected: "2aad:6503 (SP5K_USB_MODE_PCCAM)",
        });
    }
    let payload = cmd.to_xu_payload();
    transport.uvc_xu_set_cur(UVC_XU_CS_FWD_CMD, &payload)
}

/// Check whether a raw `BootKey` register value satisfies `Clbt` calibration mode entry
/// (`(boot_key & 0x00300002) == 0x00300002`, `SPEC.md` §3.2).
pub const fn matches_clbt_boot_key(boot_key: u32) -> bool {
    (boot_key & BOOT_KEY_CLBT_MASK) == BOOT_KEY_CLBT_MASK
}
