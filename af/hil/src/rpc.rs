//! Compact, transport-agnostic IEEE-CRC32-framed `af-hil-rpc` v1 wire protocol.
//!
//! Runs unchanged over any `std::io::Read + std::io::Write` byte stream:
//! - USB-C CDC-ACM serial device (`/dev/ttyACM0`, `/dev/cu.usbmodem*`),
//! - wireless or wired byte-stream socket passed in as `Read + Write`,
//! - UNIX domain socket (`std::os::unix::net::UnixStream`),
//! - process stdio / OS pipes, or
//! - in-memory lockstep/threaded [`duplex_pair`] channels.
//!
//! Frame layout (little-endian, 16-byte header + `len` payload + 4-byte trailer):
//! ```text
//!   [0..4)   magic   = b"AFHR" (0x52484641 LE)
//!   [4]      version = 1
//!   [5]      kind    = 1 (Request) | 2 (Response) | 3 (Error)
//!   [6]      opcode  = RpcOp as u8
//!   [7]      flags   = bit0: binary hot-swap encoding
//!   [8..12)  seq     = u32 monotonic request/response correlation ID
//!   [12..16) len     = u32 payload byte length (<= MAX_RPC_PAYLOAD_BYTES)
//!   [16..16+len)     = payload bytes
//!   [16+len..20+len) = IEEE 802.3 CRC-32 over [0..16+len)
//! ```

use std::collections::VecDeque;
use std::io::{self, Read, Write};
use std::sync::{Arc, Condvar, Mutex};

use serde::{de::DeserializeOwned, Deserialize, Serialize};

use crate::transport::{
    BenchReceipt, BenchRequest, ControllerSlot, DeviceCaps, DeviceHealth, HotSwapPayload,
    HotSwapReceipt, HotSwapSlot, LiveSnapshot, RawStillAnchor, SafetyViolationKind, StepReceipt,
    TetherError, TetherTier, TetherTransport, TrialOutcome, TrialRequest,
};

/// 4-byte `af-hil-rpc` frame magic (`"AFHR"`).
pub const RPC_MAGIC: [u8; 4] = *b"AFHR";
/// Wire protocol version.
pub const RPC_VERSION: u8 = 1;
/// Fixed header size in bytes.
pub const RPC_HEADER_BYTES: usize = 16;
/// Fixed trailing IEEE CRC-32 size in bytes.
pub const RPC_TRAILER_BYTES: usize = 4;
/// Maximum allowed single-frame payload (`20 MiB`, bounds allocation against malformed headers).
pub const MAX_RPC_PAYLOAD_BYTES: usize = 20 * 1024 * 1024;
/// Header flag marking zero-overhead binary `HotSwapPayload` framing.
const FLAG_BINARY_HOTSWAP: u8 = 1 << 0;

/// Wire frame kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FrameKind {
    Request = 1,
    Response = 2,
    Error = 3,
}

impl FrameKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Request),
            2 => Some(Self::Response),
            3 => Some(Self::Error),
            _ => None,
        }
    }
}

/// Wire operation code covering all Tier 0, Tier 1, and Tier 2 verbs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum RpcOp {
    Probe = 0x01,
    Health = 0x02,
    Heartbeat = 0x03,
    StepTo = 0x04,
    SetAperture = 0x05,
    CaptureSnapshot = 0x06,
    CaptureRawStill = 0x07,
    HotSwap = 0x08,
    BenchModel = 0x09,
    SetControllerSlot = 0x0a,
    RunAfTrial = 0x0b,
    RevertToStock = 0x0c,
}

impl RpcOp {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0x01 => Some(Self::Probe),
            0x02 => Some(Self::Health),
            0x03 => Some(Self::Heartbeat),
            0x04 => Some(Self::StepTo),
            0x05 => Some(Self::SetAperture),
            0x06 => Some(Self::CaptureSnapshot),
            0x07 => Some(Self::CaptureRawStill),
            0x08 => Some(Self::HotSwap),
            0x09 => Some(Self::BenchModel),
            0x0a => Some(Self::SetControllerSlot),
            0x0b => Some(Self::RunAfTrial),
            0x0c => Some(Self::RevertToStock),
            _ => None,
        }
    }
}

/// Parsed and CRC32-verified `af-hil-rpc` frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RpcFrame {
    pub kind: FrameKind,
    pub op: RpcOp,
    pub flags: u8,
    pub seq: u32,
    pub payload: Vec<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum WireErrorDetail {
    Unsupported {
        required: TetherTier,
        actual: TetherTier,
    },
    Safety {
        kind: SafetyViolationKind,
    },
    CrcMismatch {
        expected: u32,
        actual: u32,
    },
    HeartbeatExpired {
        elapsed_ms: u64,
        limit_ms: u64,
    },
    LensChanged {
        expected: String,
        actual: String,
    },
}

#[derive(Debug, Serialize, Deserialize)]
struct WireError {
    code: u16,
    message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    detail: Option<WireErrorDetail>,
}

impl WireError {
    fn into_tether_error(self) -> TetherError {
        match self.detail {
            Some(WireErrorDetail::Unsupported { required, actual }) => {
                TetherError::UnsupportedCapability {
                    op: "remote_rpc",
                    required,
                    actual,
                }
            }
            Some(WireErrorDetail::Safety { kind }) => TetherError::SafetyViolation {
                kind,
                detail: self.message,
            },
            Some(WireErrorDetail::CrcMismatch { expected, actual }) => {
                TetherError::CrcMismatch { expected, actual }
            }
            Some(WireErrorDetail::HeartbeatExpired {
                elapsed_ms,
                limit_ms,
            }) => TetherError::HeartbeatExpired {
                elapsed_ms,
                limit_ms,
            },
            Some(WireErrorDetail::LensChanged { expected, actual }) => {
                TetherError::LensChanged { expected, actual }
            }
            None => match self.code {
                ERR_UNSUPPORTED => TetherError::UnsupportedCapability {
                    op: "remote_rpc",
                    required: TetherTier::Tier2LiveLoop,
                    actual: TetherTier::Tier0Stock,
                },
                ERR_SAFETY => TetherError::SafetyViolation {
                    kind: SafetyViolationKind::ConfigInvalid,
                    detail: self.message,
                },
                ERR_CRC_MISMATCH => TetherError::CrcMismatch {
                    expected: 0,
                    actual: 1,
                },
                ERR_HEARTBEAT_EXPIRED => TetherError::HeartbeatExpired {
                    elapsed_ms: 1,
                    limit_ms: 0,
                },
                ERR_INVALID_ARG => TetherError::InvalidArgument(self.message),
                ERR_PROTOCOL => TetherError::Protocol(self.message),
                ERR_LENS_CHANGED => TetherError::LensChanged {
                    expected: String::new(),
                    actual: self.message,
                },
                other => TetherError::DeviceRejected {
                    code: other,
                    message: self.message,
                },
            },
        }
    }
}

enum HeaderRead {
    Complete,
    CleanEof,
    IdleTimeout,
}

enum FrameRead {
    Frame(RpcFrame),
    CleanEof,
    IdleTimeout,
}

#[derive(Debug, Serialize, Deserialize)]
struct StepReq {
    target_steps: i32,
    max_velocity_sps: u32,
}

/// Encodes an [`RpcFrame`] into a complete CRC32-protected wire byte buffer.
pub fn encode_frame(frame: &RpcFrame) -> Result<Vec<u8>, TetherError> {
    if frame.payload.len() > MAX_RPC_PAYLOAD_BYTES {
        return Err(TetherError::Protocol(format!(
            "RPC payload {} B exceeds cap {MAX_RPC_PAYLOAD_BYTES} B",
            frame.payload.len()
        )));
    }
    let len_u32 = u32::try_from(frame.payload.len())
        .map_err(|_| TetherError::Protocol("RPC payload length overflow".to_string()))?;
    let mut buf = Vec::with_capacity(RPC_HEADER_BYTES + frame.payload.len() + RPC_TRAILER_BYTES);
    buf.extend_from_slice(&RPC_MAGIC);
    buf.push(RPC_VERSION);
    buf.push(frame.kind as u8);
    buf.push(frame.op as u8);
    buf.push(frame.flags);
    buf.extend_from_slice(&frame.seq.to_le_bytes());
    buf.extend_from_slice(&len_u32.to_le_bytes());
    buf.extend_from_slice(&frame.payload);
    let crc = crc32fast::hash(&buf);
    buf.extend_from_slice(&crc.to_le_bytes());
    Ok(buf)
}

/// Writes and flushes a single CRC32-framed [`RpcFrame`] to `writer`.
pub fn write_frame<W: Write>(writer: &mut W, frame: &RpcFrame) -> Result<(), TetherError> {
    let raw = encode_frame(frame)?;
    writer
        .write_all(&raw)
        .and_then(|()| writer.flush())
        .map_err(map_io_err)
}

/// Reads and verifies a single [`RpcFrame`] from `reader`.
/// Returns `Ok(None)` on clean EOF at a frame boundary (peer disconnected).
pub fn read_frame<R: Read>(reader: &mut R) -> Result<Option<RpcFrame>, TetherError> {
    match read_frame_poll(reader, false)? {
        FrameRead::Frame(f) => Ok(Some(f)),
        FrameRead::CleanEof | FrameRead::IdleTimeout => Ok(None),
    }
}

fn read_frame_poll<R: Read>(
    reader: &mut R,
    allow_idle_timeout: bool,
) -> Result<FrameRead, TetherError> {
    let mut hdr = [0u8; RPC_HEADER_BYTES];
    match read_header_or_eof(reader, &mut hdr, allow_idle_timeout)? {
        HeaderRead::Complete => {}
        HeaderRead::CleanEof => return Ok(FrameRead::CleanEof),
        HeaderRead::IdleTimeout => return Ok(FrameRead::IdleTimeout),
    }
    if hdr[0..4] != RPC_MAGIC {
        return Err(TetherError::Protocol(format!(
            "bad af-hil-rpc magic {:02x?}",
            &hdr[0..4]
        )));
    }
    if hdr[4] != RPC_VERSION {
        return Err(TetherError::Protocol(format!(
            "unsupported af-hil-rpc version {} (expected {RPC_VERSION})",
            hdr[4]
        )));
    }
    let len = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
    if len > MAX_RPC_PAYLOAD_BYTES {
        return Err(TetherError::Protocol(format!(
            "declared RPC payload {len} B exceeds cap {MAX_RPC_PAYLOAD_BYTES} B"
        )));
    }
    let mut payload = vec![0u8; len];
    if len > 0 {
        reader.read_exact(&mut payload).map_err(map_io_err)?;
    }
    let mut trailer = [0u8; RPC_TRAILER_BYTES];
    reader.read_exact(&mut trailer).map_err(map_io_err)?;
    let expected_crc = u32::from_le_bytes(trailer);

    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&hdr);
    hasher.update(&payload);
    let actual_crc = hasher.finalize();
    if actual_crc != expected_crc {
        return Err(TetherError::CrcMismatch {
            expected: expected_crc,
            actual: actual_crc,
        });
    }

    let Some(kind) = FrameKind::from_u8(hdr[5]) else {
        return Err(TetherError::Protocol(format!(
            "unknown RPC frame kind 0x{:02x}",
            hdr[5]
        )));
    };
    let Some(op) = RpcOp::from_u8(hdr[6]) else {
        return Err(TetherError::Protocol(format!(
            "unknown RPC opcode 0x{:02x}",
            hdr[6]
        )));
    };
    let flags = hdr[7];
    let seq = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    Ok(FrameRead::Frame(RpcFrame {
        kind,
        op,
        flags,
        seq,
        payload,
    }))
}

/// Compact binary encoding for `HotSwapPayload` (avoids JSON inflation on multi-MB models):
/// `[0] slot: u8, [1] tag_len: u8, [2..6) crc32: u32 LE, [6..10) data_len: u32 LE, tag, data`.
pub fn encode_hotswap_binary(p: &HotSwapPayload) -> Result<Vec<u8>, TetherError> {
    let tag = p.schema_tag.as_bytes();
    let tag_len = u8::try_from(tag.len())
        .map_err(|_| TetherError::InvalidArgument("schema_tag exceeds 255 bytes".to_string()))?;
    let data_len = u32::try_from(p.data.len())
        .map_err(|_| TetherError::InvalidArgument("hotswap data exceeds u32::MAX".to_string()))?;
    let mut out = Vec::with_capacity(10 + tag.len() + p.data.len());
    out.push(p.slot.as_u8());
    out.push(tag_len);
    out.extend_from_slice(&p.crc32.to_le_bytes());
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(&p.data);
    Ok(out)
}

/// Decodes a compact binary `HotSwapPayload` without hiding inner CRC mismatches.
pub fn decode_hotswap_binary(buf: &[u8]) -> Result<HotSwapPayload, TetherError> {
    if buf.len() < 10 {
        return Err(TetherError::Protocol(
            "truncated binary hotswap header".to_string(),
        ));
    }
    let Some(slot) = HotSwapSlot::from_u8(buf[0]) else {
        return Err(TetherError::Protocol(format!(
            "invalid hotswap slot {}",
            buf[0]
        )));
    };
    let tag_len = buf[1] as usize;
    let crc32 = u32::from_le_bytes([buf[2], buf[3], buf[4], buf[5]]);
    let data_len = u32::from_le_bytes([buf[6], buf[7], buf[8], buf[9]]) as usize;
    let expected_total = 10usize
        .checked_add(tag_len)
        .and_then(|v| v.checked_add(data_len))
        .ok_or_else(|| TetherError::Protocol("binary hotswap length overflow".to_string()))?;
    if buf.len() != expected_total {
        return Err(TetherError::Protocol(format!(
            "binary hotswap size mismatch: got {} B, expected {expected_total} B",
            buf.len()
        )));
    }
    let schema_tag = std::str::from_utf8(&buf[10..10 + tag_len])
        .map_err(|_| TetherError::Protocol("non-UTF8 hotswap schema_tag".to_string()))?
        .to_string();
    let data = buf[10 + tag_len..].to_vec();
    Ok(HotSwapPayload {
        slot,
        schema_tag,
        crc32,
        data,
    })
}

/// Host-side `af-hil-rpc` client implementing [`TetherTransport`] over any `Read + Write`.
pub struct RpcClient<R: Read, W: Write> {
    reader: R,
    writer: W,
    next_seq: u32,
}

impl<R: Read, W: Write> RpcClient<R, W> {
    pub fn new(reader: R, writer: W) -> Self {
        Self {
            reader,
            writer,
            next_seq: 1,
        }
    }

    fn call_raw(&mut self, op: RpcOp, flags: u8, payload: Vec<u8>) -> Result<Vec<u8>, TetherError> {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        let req = RpcFrame {
            kind: FrameKind::Request,
            op,
            flags,
            seq,
            payload,
        };
        write_frame(&mut self.writer, &req)?;
        let Some(rsp) = read_frame(&mut self.reader)? else {
            return Err(TetherError::Disconnected(
                "EOF waiting for af-hil-rpc response".to_string(),
            ));
        };
        if rsp.seq != seq || rsp.op != op {
            return Err(TetherError::Protocol(format!(
                "RPC response mismatch: expected (op={op:?}, seq={seq}), got (op={:?}, seq={})",
                rsp.op, rsp.seq
            )));
        }
        match rsp.kind {
            FrameKind::Response => Ok(rsp.payload),
            FrameKind::Error => {
                let err: WireError = decode_json(&rsp.payload)?;
                Err(err.into_tether_error())
            }
            FrameKind::Request => Err(TetherError::Protocol(
                "unexpected Request frame received by client".to_string(),
            )),
        }
    }

    fn call_json<Req: Serialize, Rsp: DeserializeOwned>(
        &mut self,
        op: RpcOp,
        req: &Req,
    ) -> Result<Rsp, TetherError> {
        let payload = encode_json(req)?;
        let rsp = self.call_raw(op, 0, payload)?;
        decode_json(&rsp)
    }

    fn call_empty<Rsp: DeserializeOwned>(&mut self, op: RpcOp) -> Result<Rsp, TetherError> {
        let rsp = self.call_raw(op, 0, Vec::new())?;
        decode_json(&rsp)
    }
}

impl<R: Read, W: Write> TetherTransport for RpcClient<R, W> {
    fn probe(&mut self) -> Result<DeviceCaps, TetherError> {
        self.call_empty(RpcOp::Probe)
    }

    fn health(&mut self) -> Result<DeviceHealth, TetherError> {
        self.call_empty(RpcOp::Health)
    }

    fn heartbeat(&mut self, ttl_ms: u32) -> Result<DeviceHealth, TetherError> {
        self.call_json(RpcOp::Heartbeat, &ttl_ms)
    }

    fn step_to(
        &mut self,
        target_steps: i32,
        max_velocity_sps: u32,
    ) -> Result<StepReceipt, TetherError> {
        self.call_json(
            RpcOp::StepTo,
            &StepReq {
                target_steps,
                max_velocity_sps,
            },
        )
    }

    fn set_aperture(&mut self, f_number: f64) -> Result<f64, TetherError> {
        self.call_json(RpcOp::SetAperture, &f_number)
    }

    fn capture_snapshot(&mut self) -> Result<LiveSnapshot, TetherError> {
        self.call_empty(RpcOp::CaptureSnapshot)
    }

    fn capture_raw_still(&mut self) -> Result<RawStillAnchor, TetherError> {
        self.call_empty(RpcOp::CaptureRawStill)
    }

    fn hot_swap(&mut self, payload: &HotSwapPayload) -> Result<HotSwapReceipt, TetherError> {
        let raw = encode_hotswap_binary(payload)?;
        let rsp = self.call_raw(RpcOp::HotSwap, FLAG_BINARY_HOTSWAP, raw)?;
        decode_json(&rsp)
    }

    fn bench_model(&mut self, req: &BenchRequest) -> Result<BenchReceipt, TetherError> {
        self.call_json(RpcOp::BenchModel, req)
    }

    fn set_controller_slot(&mut self, slot: ControllerSlot) -> Result<ControllerSlot, TetherError> {
        self.call_json(RpcOp::SetControllerSlot, &slot)
    }

    fn run_af_trial(&mut self, req: &TrialRequest) -> Result<TrialOutcome, TetherError> {
        self.call_json(RpcOp::RunAfTrial, req)
    }

    fn revert_to_stock(&mut self) -> Result<DeviceHealth, TetherError> {
        self.call_empty(RpcOp::RevertToStock)
    }
}

/// Canonical wire error status codes returned in `FrameKind::Error`.
pub const ERR_UNSUPPORTED: u16 = 4001;
pub const ERR_SAFETY: u16 = 4002;
pub const ERR_CRC_MISMATCH: u16 = 4003;
pub const ERR_HEARTBEAT_EXPIRED: u16 = 4004;
pub const ERR_INVALID_ARG: u16 = 4005;
pub const ERR_PROTOCOL: u16 = 4006;
pub const ERR_LENS_CHANGED: u16 = 4007;
pub const ERR_DEVICE: u16 = 5000;

/// Device-side RPC dispatcher (implemented by on-camera RAM agents like `af-camd`
/// or any [`TetherTransport`] backend).
pub struct RpcServer<H: TetherTransport> {
    handler: H,
    requests_served: u64,
    crc_errors: u64,
    disconnect_reverts: u64,
}

impl<H: TetherTransport> RpcServer<H> {
    pub fn new(handler: H) -> Self {
        Self {
            handler,
            requests_served: 0,
            crc_errors: 0,
            disconnect_reverts: 0,
        }
    }

    pub fn handler(&self) -> &H {
        &self.handler
    }

    pub fn handler_mut(&mut self) -> &mut H {
        &mut self.handler
    }

    pub fn into_handler(self) -> H {
        self.handler
    }

    pub const fn requests_served(&self) -> u64 {
        self.requests_served
    }

    pub const fn crc_errors(&self) -> u64 {
        self.crc_errors
    }

    pub const fn disconnect_reverts(&self) -> u64 {
        self.disconnect_reverts
    }

    /// Processes a single incoming frame from `reader` and writes its reply to `writer`.
    /// Returns `Ok(false)` on clean EOF after automatically reverting `handler` to `Stock`.
    pub fn serve_one<R: Read, W: Write>(
        &mut self,
        reader: &mut R,
        writer: &mut W,
    ) -> Result<bool, TetherError> {
        let req = loop {
            match read_frame_poll(reader, true) {
                Ok(FrameRead::Frame(f)) => break f,
                Ok(FrameRead::IdleTimeout) => {
                    // Clean frame-boundary read timeout: tick the backend's wall-clock
                    // dead-man heartbeat watchdog so a silent hung host auto-reverts to
                    // `Stock` after `ttl_ms` without waiting for EOF!
                    let _ = self.handler.poll_watchdog();
                }
                Ok(FrameRead::CleanEof) => {
                    let _ = self.handler.revert_to_stock();
                    self.disconnect_reverts += 1;
                    return Ok(false);
                }
                Err(e) => {
                    if matches!(e, TetherError::CrcMismatch { .. }) {
                        self.crc_errors += 1;
                    }
                    let _ = self.handler.revert_to_stock();
                    self.disconnect_reverts += 1;
                    return Err(e);
                }
            }
        };
        let rsp = self.dispatch_frame(req);
        if let Err(e) = write_frame(writer, &rsp) {
            let _ = self.handler.revert_to_stock();
            self.disconnect_reverts += 1;
            return Err(e);
        }
        self.requests_served += 1;
        Ok(true)
    }

    /// Serves requests in a loop until clean client disconnect, reverting to `Stock` on exit.
    pub fn serve_until_eof<R: Read, W: Write>(
        &mut self,
        reader: &mut R,
        writer: &mut W,
    ) -> Result<u64, TetherError> {
        let start = self.requests_served;
        while self.serve_one(reader, writer)? {}
        Ok(self.requests_served - start)
    }

    /// Pure frame-to-frame dispatch (usable with serial packetizers or async adapters).
    pub fn dispatch_frame(&mut self, req: RpcFrame) -> RpcFrame {
        if req.kind != FrameKind::Request {
            return make_error_frame(
                req.op,
                req.seq,
                ERR_PROTOCOL,
                "server expected Request frame".to_string(),
            );
        }
        let res: Result<Vec<u8>, TetherError> = match req.op {
            RpcOp::Probe => self.handler.probe().and_then(|v| encode_json(&v)),
            RpcOp::Health => self.handler.health().and_then(|v| encode_json(&v)),
            RpcOp::Heartbeat => decode_json::<u32>(&req.payload)
                .and_then(|ttl| self.handler.heartbeat(ttl))
                .and_then(|v| encode_json(&v)),
            RpcOp::StepTo => decode_json::<StepReq>(&req.payload)
                .and_then(|s| self.handler.step_to(s.target_steps, s.max_velocity_sps))
                .and_then(|v| encode_json(&v)),
            RpcOp::SetAperture => decode_json::<f64>(&req.payload)
                .and_then(|f| self.handler.set_aperture(f))
                .and_then(|v| encode_json(&v)),
            RpcOp::CaptureSnapshot => self
                .handler
                .capture_snapshot()
                .and_then(|v| encode_json(&v)),
            RpcOp::CaptureRawStill => self
                .handler
                .capture_raw_still()
                .and_then(|v| encode_json(&v)),
            RpcOp::HotSwap => {
                let decoded = if (req.flags & FLAG_BINARY_HOTSWAP) != 0 {
                    decode_hotswap_binary(&req.payload)
                } else {
                    decode_json::<HotSwapPayload>(&req.payload)
                };
                decoded.and_then(|p| {
                    let actual = crc32fast::hash(&p.data);
                    if actual != p.crc32 {
                        return Err(TetherError::CrcMismatch {
                            expected: p.crc32,
                            actual,
                        });
                    }
                    self.handler.hot_swap(&p).and_then(|v| encode_json(&v))
                })
            }
            RpcOp::BenchModel => decode_json::<BenchRequest>(&req.payload)
                .and_then(|b| self.handler.bench_model(&b))
                .and_then(|v| encode_json(&v)),
            RpcOp::SetControllerSlot => decode_json::<ControllerSlot>(&req.payload)
                .and_then(|s| self.handler.set_controller_slot(s))
                .and_then(|v| encode_json(&v)),
            RpcOp::RunAfTrial => decode_json::<TrialRequest>(&req.payload)
                .and_then(|t| self.handler.run_af_trial(&t))
                .and_then(|v| encode_json(&v)),
            RpcOp::RevertToStock => self.handler.revert_to_stock().and_then(|v| encode_json(&v)),
        };

        match res {
            Ok(payload) => RpcFrame {
                kind: FrameKind::Response,
                op: req.op,
                flags: 0,
                seq: req.seq,
                payload,
            },
            Err(err) => {
                let code = error_code(&err);
                let detail = wire_error_detail(&err);
                make_error_frame_with_detail(req.op, req.seq, code, err.to_string(), detail)
            }
        }
    }
}

fn wire_error_detail(err: &TetherError) -> Option<WireErrorDetail> {
    match err {
        TetherError::UnsupportedCapability {
            required, actual, ..
        } => Some(WireErrorDetail::Unsupported {
            required: *required,
            actual: *actual,
        }),
        TetherError::SafetyViolation { kind, .. } => Some(WireErrorDetail::Safety { kind: *kind }),
        TetherError::CrcMismatch { expected, actual } => Some(WireErrorDetail::CrcMismatch {
            expected: *expected,
            actual: *actual,
        }),
        TetherError::HeartbeatExpired {
            elapsed_ms,
            limit_ms,
        } => Some(WireErrorDetail::HeartbeatExpired {
            elapsed_ms: *elapsed_ms,
            limit_ms: *limit_ms,
        }),
        TetherError::LensChanged { expected, actual } => Some(WireErrorDetail::LensChanged {
            expected: expected.clone(),
            actual: actual.clone(),
        }),
        _ => None,
    }
}

fn error_code(err: &TetherError) -> u16 {
    match err {
        TetherError::UnsupportedCapability { .. } => ERR_UNSUPPORTED,
        TetherError::SafetyViolation { .. } => ERR_SAFETY,
        TetherError::CrcMismatch { .. } => ERR_CRC_MISMATCH,
        TetherError::HeartbeatExpired { .. } => ERR_HEARTBEAT_EXPIRED,
        TetherError::InvalidArgument(_) => ERR_INVALID_ARG,
        TetherError::Protocol(_) => ERR_PROTOCOL,
        TetherError::LensChanged { .. } => ERR_LENS_CHANGED,
        TetherError::DeviceRejected { code, .. } => *code,
        TetherError::SceneMotionRejected { .. }
        | TetherError::Io(_)
        | TetherError::Disconnected(_) => ERR_DEVICE,
    }
}

fn make_error_frame(op: RpcOp, seq: u32, code: u16, message: String) -> RpcFrame {
    make_error_frame_with_detail(op, seq, code, message, None)
}

fn make_error_frame_with_detail(
    op: RpcOp,
    seq: u32,
    code: u16,
    message: String,
    detail: Option<WireErrorDetail>,
) -> RpcFrame {
    let payload = match serde_json::to_vec(&WireError {
        code,
        message,
        detail,
    }) {
        Ok(b) => b,
        Err(_) => b"{\"code\":5000,\"message\":\"internal encode failure\"}".to_vec(),
    };
    RpcFrame {
        kind: FrameKind::Error,
        op,
        flags: 0,
        seq,
        payload,
    }
}

fn encode_json<T: Serialize>(v: &T) -> Result<Vec<u8>, TetherError> {
    serde_json::to_vec(v).map_err(|e| TetherError::Protocol(format!("JSON encode: {e}")))
}

fn decode_json<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, TetherError> {
    serde_json::from_slice(bytes).map_err(|e| TetherError::Protocol(format!("JSON decode: {e}")))
}

fn read_header_or_eof<R: Read>(
    r: &mut R,
    buf: &mut [u8],
    allow_idle_timeout: bool,
) -> Result<HeaderRead, TetherError> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match r.read(&mut buf[filled..]) {
            Ok(0) if filled == 0 => return Ok(HeaderRead::CleanEof),
            Ok(0) => {
                return Err(TetherError::Protocol(format!(
                    "truncated af-hil-rpc header ({filled}/{} B)",
                    buf.len()
                )));
            }
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e)
                if allow_idle_timeout
                    && filled == 0
                    && matches!(
                        e.kind(),
                        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                    ) =>
            {
                return Ok(HeaderRead::IdleTimeout);
            }
            Err(e) => return Err(map_io_err(e)),
        }
    }
    Ok(HeaderRead::Complete)
}

fn map_io_err(e: io::Error) -> TetherError {
    if matches!(
        e.kind(),
        io::ErrorKind::UnexpectedEof
            | io::ErrorKind::BrokenPipe
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::ConnectionAborted
    ) {
        TetherError::Disconnected(e.to_string())
    } else {
        TetherError::Io(e.to_string())
    }
}

// =============================================================================
// In-memory thread-safe full-duplex byte pipe (serial/socket test & sim seam)
// =============================================================================

struct ByteQueue {
    buf: VecDeque<u8>,
    closed: bool,
}

#[derive(Clone)]
struct SharedPipe {
    state: Arc<(Mutex<ByteQueue>, Condvar)>,
}

impl SharedPipe {
    fn new() -> Self {
        Self {
            state: Arc::new((
                Mutex::new(ByteQueue {
                    buf: VecDeque::with_capacity(4096),
                    closed: false,
                }),
                Condvar::new(),
            )),
        }
    }

    fn close(&self) {
        let (lock, cv) = &*self.state;
        if let Ok(mut q) = lock.lock() {
            q.closed = true;
            cv.notify_all();
        }
    }
}

/// Read half of an in-memory duplex stream (closes stream on [`Drop`]).
pub struct PipeReader(SharedPipe);

impl Drop for PipeReader {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// Write half of an in-memory duplex stream (closes stream on [`Drop`]).
pub struct PipeWriter(SharedPipe);

impl Read for PipeReader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        let (lock, cv) = &*self.0.state;
        let mut q = lock
            .lock()
            .map_err(|_| io::Error::other("pipe mutex poisoned"))?;
        while q.buf.is_empty() && !q.closed {
            q = cv
                .wait(q)
                .map_err(|_| io::Error::other("pipe condvar poisoned"))?;
        }
        if q.buf.is_empty() {
            return Ok(0);
        }
        let n = out.len().min(q.buf.len());
        for slot in out.iter_mut().take(n) {
            if let Some(b) = q.buf.pop_front() {
                *slot = b;
            }
        }
        Ok(n)
    }
}

impl Write for PipeWriter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let (lock, cv) = &*self.0.state;
        let mut q = lock
            .lock()
            .map_err(|_| io::Error::other("pipe mutex poisoned"))?;
        if q.closed {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "pipe closed"));
        }
        q.buf.extend(data);
        cv.notify_one();
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for PipeWriter {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// Creates a connected bidirectional in-memory byte channel pair:
/// `((client_rx, client_tx), (server_rx, server_tx))`.
pub fn duplex_pair() -> ((PipeReader, PipeWriter), (PipeReader, PipeWriter)) {
    let c2s = SharedPipe::new();
    let s2c = SharedPipe::new();
    (
        (PipeReader(s2c.clone()), PipeWriter(c2s.clone())),
        (PipeReader(c2s), PipeWriter(s2c)),
    )
}
