//! Zero-flash, protocol-level Panasonic Lumix stock Wi-Fi `cam.cgi` codec,
//! UDP MJPEG live-view frame-header parser, and [`TetherTransport`] adapter for
//! DMC-GM1 (`panasonic_gm1_12_32`) and DMC-GM5 (`panasonic_gm5_12_32`) with the
//! ringless `H-FS12032` 12-32 mm f/3.5-5.6 MEGA O.I.S. lens.
//!
//! Transport boundary discipline:
//! - All HTTP GET requests and UDP live-view datagram reads are abstracted
//!   behind the injected [`CamCgiClient`] trait. This module contains zero raw
//!   sockets, zero hand-rolled HTTP wire framing, zero external HTTP crates,
//!   and zero firmware addresses or flash operations.
//! - Operates strictly at [`TetherTier::Tier0Stock`] (`ram_hot_swap = false`,
//!   `on_silicon_bench = false`, `ab_controller_switch = false`,
//!   `flash_write_count = 0`).
//! - Because `cam.cgi` exposes no read-only focus-position query without
//!   stepping, [`PanasonicWifiTransport`] performs an initial single
//!   `normal`-speed MF step (`sync_focus_position`) to seed `position_steps`
//!   and `device_max_steps` before bounded closed-loop `step_to` commands run
//!   through [`crate::GuardedTransport`].
//! - Both GM1 (`comm_proto_ver 1.1`) and GM5 (`comm_proto_ver 1.4`) are
//!   sessionless over Direct AP Wi-Fi (`http://192.168.54.1/cam.cgi`) and
//!   require no pairing token or session header.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::safety::CameraHilProfile;
use crate::transport::{
    BenchReceipt, BenchRequest, ColorFilterKind, ControllerSlot, DeviceCaps, DeviceHealth,
    HotSwapPayload, HotSwapReceipt, LiveSnapshot, LiveViewObs, RawStillAnchor, StepReceipt,
    TetherError, TetherTier, TetherTransport, TrialOutcome, TrialRequest,
};

/// Canonical `cam.cgi` HTTP endpoint path (Direct AP default host `192.168.54.1:80`).
pub const CAM_CGI_PATH: &str = "/cam.cgi";
/// Minimum ephemeral UDP port accepted by `mode=startstream&value=<port>`.
pub const MIN_STREAM_UDP_PORT: u16 = 49_152;
/// Default UDP live-view port used by Panasonic Lumix `startstream`.
pub const DEFAULT_STREAM_UDP_PORT: u16 = 49_199;
/// Fixed big-endian header length preceding the variable TLV block in UDP MJPEG datagrams.
pub const UDP_MJPEG_FIXED_HEADER_LEN: usize = 32;
/// Byte offset of the big-endian `u16` variable TLV block length inside the fixed header.
pub const UDP_MJPEG_TLV_LEN_OFFSET: usize = 30;
/// Maximum coordinate on the `cam.cgi` `touchaf` / `touch_trace` grid (`0..=1000`).
pub const TOUCH_GRID_MAX: u16 = 1_000;
/// Exact comma-separated field count of `mode=getinfo&type=lens` (including leading `ok`).
pub const LENS_INFO_FIELD_COUNT: usize = 12;

/// Minimal HTTP GET response returned by an injected [`CamCgiClient`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CamCgiResponse {
    pub status: u16,
    pub body: String,
}

impl CamCgiResponse {
    pub fn ensure_ok(&self, query: &str) -> Result<&str, TetherError> {
        if (200..300).contains(&self.status) {
            Ok(&self.body)
        } else {
            Err(TetherError::DeviceRejected {
                code: self.status,
                message: format!("cam.cgi?{query} returned HTTP {}", self.status),
            })
        }
    }
}

/// Optional host-decoded grayscale ROI/frame produced from a parsed UDP MJPEG
/// payload so [`PanasonicWifiTransport`] can compute real Tenengrad/contrast
/// metrics without bundling a JPEG decoder dependency inside `af/hil`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedLumaFrame {
    pub width_px: u32,
    pub height_px: u32,
    pub luma: Vec<u8>,
}

/// Minimal host-injected transport seam for `GET /cam.cgi?<query>` and UDP
/// MJPEG live-view datagrams (zero raw sockets or HTTP wire parsing here).
pub trait CamCgiClient: Send {
    /// Executes `GET /cam.cgi?<query>` (where `query` omits the leading `?`).
    fn get_cam_cgi(&mut self, query: &str) -> Result<CamCgiResponse, TetherError>;

    /// Receives the next complete UDP MJPEG datagram delivered to `udp_port`.
    fn recv_liveview_datagram(&mut self, udp_port: u16) -> Result<Vec<u8>, TetherError>;

    /// Returns a monotonic timestamp in milliseconds.
    fn now_ms(&self) -> u64;

    /// Optionally decodes a validated JPEG slice (`0xFFD8..0xFFD9`) into 8-bit
    /// luma pixels for live-view sharpness evaluation.
    fn decode_jpeg_luma(&self, _jpeg: &[u8]) -> Result<Option<DecodedLumaFrame>, TetherError> {
        Ok(None)
    }
}

/// Supported Panasonic Lumix GM-series Micro Four Thirds bodies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PanasonicGmBody {
    Gm1,
    Gm5,
}

impl PanasonicGmBody {
    pub const fn profile_id(self) -> &'static str {
        match self {
            Self::Gm1 => "panasonic_gm1_12_32",
            Self::Gm5 => "panasonic_gm5_12_32",
        }
    }

    pub const fn expected_comm_proto_ver(self) -> &'static str {
        match self {
            Self::Gm1 => "1.1",
            Self::Gm5 => "1.4",
        }
    }
}

/// Relative manual-focus step command for `mode=camctrl&type=focus&value=...`
/// (distinct from the `mode=camcmd` power-zoom command table).
///
/// `tele-*` steps toward infinity (`0`); `wide-*` steps toward MFD (`max_pos`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FocusStepCmd {
    TeleNormal,
    TeleFast,
    WideNormal,
    WideFast,
}

impl FocusStepCmd {
    pub const fn as_wire(self) -> &'static str {
        match self {
            Self::TeleNormal => "tele-normal",
            Self::TeleFast => "tele-fast",
            Self::WideNormal => "wide-normal",
            Self::WideFast => "wide-fast",
        }
    }

    pub const fn is_normal(self) -> bool {
        matches!(self, Self::TeleNormal | Self::WideNormal)
    }
}

/// Camera focus mode for `mode=setsetting&type=focusmode&value=...`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FocusMode {
    Afs,
    Aff,
    Afc,
    Mf,
}

impl FocusMode {
    pub const fn as_wire(self) -> &'static str {
        match self {
            Self::Afs => "afs",
            Self::Aff => "aff",
            Self::Afc => "afc",
            Self::Mf => "mf",
        }
    }
}

/// Camera AF-area mode for `mode=setsetting&type=afmode&value=...`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AfMode {
    FaceDetection,
    AfTracking,
    Area23,
    Area1,
    Pinpoint,
}

impl AfMode {
    pub const fn as_wire(self) -> &'static str {
        match self {
            Self::FaceDetection => "facedetection",
            Self::AfTracking => "aftracking",
            Self::Area23 => "23area",
            Self::Area1 => "1area",
            Self::Pinpoint => "pinpoint",
        }
    }
}

/// Live-view MJPEG resolution for `mode=setsetting&type=liveviewsize&value=...`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LiveViewSize {
    Qvga,
    Vga,
}

impl LiveViewSize {
    pub const fn as_wire(self) -> &'static str {
        match self {
            Self::Qvga => "qvga",
            Self::Vga => "vga",
        }
    }

    pub const fn nominal_dimensions_4_3(self) -> (u32, u32) {
        match self {
            Self::Qvga => (320, 240),
            Self::Vga => (640, 480),
        }
    }
}

/// Drag phase for `mode=camctrl&type=touch_trace&value=...&value2=<x>/<y>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TouchTracePhase {
    Start,
    Continue,
    Stop,
}

impl TouchTracePhase {
    pub const fn as_wire(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::Continue => "continue",
            Self::Stop => "stop",
        }
    }
}

/// Validated touch coordinate on the `0..=1000` `cam.cgi` grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TouchPoint {
    x: u16,
    y: u16,
}

impl TouchPoint {
    pub fn new(x: u16, y: u16) -> Result<Self, TetherError> {
        if x > TOUCH_GRID_MAX || y > TOUCH_GRID_MAX {
            return Err(TetherError::InvalidArgument(format!(
                "touch coordinate ({x}, {y}) outside 0..={TOUCH_GRID_MAX}"
            )));
        }
        Ok(Self { x, y })
    }

    pub fn from_norm(x_norm: f64, y_norm: f64) -> Result<Self, TetherError> {
        if !x_norm.is_finite()
            || !y_norm.is_finite()
            || !(0.0..=1.0).contains(&x_norm)
            || !(0.0..=1.0).contains(&y_norm)
        {
            return Err(TetherError::InvalidArgument(format!(
                "normalized touch coordinate ({x_norm}, {y_norm}) outside [0.0, 1.0]"
            )));
        }
        let scale = f64::from(TOUCH_GRID_MAX);
        Ok(Self {
            x: (x_norm * scale).round() as u16,
            y: (y_norm * scale).round() as u16,
        })
    }

    pub const fn x(self) -> u16 {
        self.x
    }

    pub const fn y(self) -> u16 {
        self.y
    }
}

/// Safe, zero-flash subset of verified Panasonic Lumix `cam.cgi` commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CamCgiCommand {
    RecMode,
    GetCapability,
    GetLensInfo,
    GetState,
    SetFocusMode(FocusMode),
    SetAfMode(AfMode),
    SetLiveViewSize(LiveViewSize),
    /// Sets aperture in APEX `1/256` units (`F = 2^(av_256 / 512)`).
    SetApertureAv256(i32),
    FocusStep(FocusStepCmd),
    OneShotAf,
    TouchAf(TouchPoint),
    TouchTrace {
        phase: TouchTracePhase,
        point: TouchPoint,
    },
    TouchAfCancel,
    StartStream {
        udp_port: u16,
    },
    StopStream,
    Capture,
}

impl CamCgiCommand {
    /// Encodes the command as a `cam.cgi` query string (without leading `?`).
    pub fn to_query(self) -> Result<String, TetherError> {
        let q = match self {
            Self::RecMode => "mode=camcmd&value=recmode".to_string(),
            Self::GetCapability => "mode=getinfo&type=capability".to_string(),
            Self::GetLensInfo => "mode=getinfo&type=lens".to_string(),
            Self::GetState => "mode=getstate".to_string(),
            Self::SetFocusMode(m) => {
                format!("mode=setsetting&type=focusmode&value={}", m.as_wire())
            }
            Self::SetAfMode(m) => format!("mode=setsetting&type=afmode&value={}", m.as_wire()),
            Self::SetLiveViewSize(sz) => {
                format!("mode=setsetting&type=liveviewsize&value={}", sz.as_wire())
            }
            Self::SetApertureAv256(av) => {
                format!("mode=setsetting&type=focal&value={av}/256")
            }
            Self::FocusStep(cmd) => format!("mode=camctrl&type=focus&value={}", cmd.as_wire()),
            Self::OneShotAf => "mode=camcmd&value=oneshot_af".to_string(),
            Self::TouchAf(pt) => {
                format!("mode=camctrl&type=touchaf&value={}/{}", pt.x(), pt.y())
            }
            Self::TouchTrace { phase, point } => format!(
                "mode=camctrl&type=touch_trace&value={}&value2={}/{}",
                phase.as_wire(),
                point.x(),
                point.y()
            ),
            Self::TouchAfCancel => "mode=camcmd&value=touch_af_cancel".to_string(),
            Self::StartStream { udp_port } => {
                if udp_port < MIN_STREAM_UDP_PORT {
                    return Err(TetherError::InvalidArgument(format!(
                        "startstream UDP port {udp_port} below ephemeral floor {MIN_STREAM_UDP_PORT}"
                    )));
                }
                format!("mode=startstream&value={udp_port}")
            }
            Self::StopStream => "mode=stopstream".to_string(),
            Self::Capture => "mode=camcmd&value=capture".to_string(),
        };
        Ok(q)
    }

    /// Formats the full request path `/cam.cgi?<query>`.
    pub fn to_request_path(self) -> Result<String, TetherError> {
        Ok(format!("{CAM_CGI_PATH}?{}", self.to_query()?))
    }
}

/// Parsed `ok,<cur_pos>,<max_pos>` reply from `mode=camctrl&type=focus`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FocusStepReply {
    pub cur_pos: i32,
    pub max_pos: i32,
}

/// Parsed `ok,<x>,<y>` reply from `mode=camctrl&type=touch_trace`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TouchTraceReply {
    pub x: i16,
    pub y: i16,
}

/// Signed rational `num/den` (`den != 0`) inside `mode=getinfo&type=lens`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LensRational {
    pub num: i32,
    pub den: i32,
}

impl LensRational {
    pub fn as_f64(self) -> f64 {
        f64::from(self.num) / f64::from(self.den)
    }

    /// Converts an APEX aperture value `AV = num/den` to F-number `2^(AV / 2)`.
    pub fn apex_av_to_f_number(self) -> f64 {
        (0.5 * self.as_f64()).exp2()
    }
}

/// Parsed 12-field CSV reply (16 `printf` specifiers) from
/// `mode=getinfo&type=lens`:
/// `ok,%d/%d,%d/%d,%d/%d,%d/%d,%d,%s,%d,%d,%s,%d/%d,%s`.
///
/// The exact 12-field wire grammar and types are verified; individual slot
/// semantics beyond AV/focal/MF/PZ bounds remain `[BENCH-VERIFY]` against live
/// camera output, so fields are named conservatively and compared as a whole
/// for mid-session lens/zoom-change detection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LensInfoReply {
    /// Fields 1..=4 (`%d/%d` × 4; aperture/AV rationals).
    pub rationals: [LensRational; 4],
    /// Field 5 (`%d`; focal/state integer, `[BENCH-VERIFY]`).
    pub focal_code: i32,
    /// Field 6 (`%s`; lens capability/MF token, `[BENCH-VERIFY]`).
    pub flag_a: String,
    /// Field 7 (`%d`; lower focal/range bound, `[BENCH-VERIFY]`).
    pub range_min: i32,
    /// Field 8 (`%d`; upper focal/range bound, `[BENCH-VERIFY]`).
    pub range_max: i32,
    /// Field 9 (`%s`; lens capability/PZ token, `[BENCH-VERIFY]`).
    pub flag_b: String,
    /// Field 10 (`%d/%d`; trailing rational).
    pub trailing_rational: LensRational,
    /// Field 11 (`%s`; trailing status/mode token, `[BENCH-VERIFY]`).
    pub flag_c: String,
}

impl LensInfoReply {
    /// Returns the canonical 12-field CSV string for deterministic fingerprinting.
    pub fn to_csv(&self) -> String {
        format!(
            "ok,{}/{},{}/{},{}/{},{}/{},{},{},{},{},{},{}/{},{}",
            self.rationals[0].num,
            self.rationals[0].den,
            self.rationals[1].num,
            self.rationals[1].den,
            self.rationals[2].num,
            self.rationals[2].den,
            self.rationals[3].num,
            self.rationals[3].den,
            self.focal_code,
            self.flag_a,
            self.range_min,
            self.range_max,
            self.flag_b,
            self.trailing_rational.num,
            self.trailing_rational.den,
            self.flag_c,
        )
    }
}

/// Parsed `mode=getstate` keepalive/health reply.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CamStateReply {
    pub batt_bars: u8,
    pub batt_max_bars: u8,
    /// Conservative lower-bound SOC% derived from discrete battery bars.
    pub battery_soc_pct: u8,
    pub cam_mode: Option<String>,
    pub remain_capacity: Option<u32>,
    pub sd_write_protect: Option<String>,
}

/// Parsed `mode=getinfo&type=capability` reply.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CamCapabilityReply {
    pub comm_proto_ver: Option<String>,
    pub oneshot_af_advertised: bool,
}

/// Parsed Panasonic Lumix UDP MJPEG live-view datagram.
///
/// Framing: 32-byte fixed big-endian header, variable TLV metadata block of
/// length `u16_be[30..32]`, followed immediately by a complete JPEG payload
/// (`0xFFD8` SOI .. `0xFFD9` EOI).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UdpMjpegFrame<'a> {
    pub fixed_header: &'a [u8; UDP_MJPEG_FIXED_HEADER_LEN],
    pub tlv_metadata: &'a [u8],
    pub jpeg_offset: usize,
    pub jpeg: &'a [u8],
    /// Optional `(width_px, height_px)` read from a JPEG `SOF0`/`SOF2` marker.
    pub dimensions: Option<(u16, u16)>,
}

/// Extracts the inner text of `<result>...</result>` from a `<camrply>` XML
/// body, or returns the trimmed text directly for plain-text CSV replies.
pub fn parse_camrply_result(body: &str) -> Result<&str, TetherError> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Err(TetherError::Protocol("empty cam.cgi reply".to_string()));
    }
    if trimmed.starts_with('<') {
        if !trimmed.contains("<camrply>") || !trimmed.contains("</camrply>") {
            return Err(TetherError::Protocol(
                "malformed cam.cgi XML: missing <camrply> envelope".to_string(),
            ));
        }
        return extract_xml_tag(trimmed, "result").ok_or_else(|| {
            TetherError::Protocol("malformed cam.cgi XML: missing <result> tag".to_string())
        });
    }
    Ok(trimmed)
}

/// Verifies a simple `ok` reply (or `<camrply><result>ok</result></camrply>`).
pub fn parse_ok_reply(body: &str) -> Result<(), TetherError> {
    let res = parse_camrply_result(body)?;
    if res == "ok" {
        Ok(())
    } else {
        Err(TetherError::DeviceRejected {
            code: 0,
            message: format!("cam.cgi returned status `{res}`"),
        })
    }
}

/// Parses `ok,<cur_pos>,<max_pos>` from `mode=camctrl&type=focus`.
pub fn parse_focus_step_reply(body: &str) -> Result<FocusStepReply, TetherError> {
    let res = parse_camrply_result(body)?;
    let parts: Vec<&str> = res.split(',').collect();
    if parts[0] != "ok" {
        return Err(TetherError::DeviceRejected {
            code: 0,
            message: format!("cam.cgi focus step rejected: `{res}`"),
        });
    }
    if parts.len() != 3 {
        return Err(TetherError::Protocol(format!(
            "expected 3 fields `ok,<cur>,<max>` in focus reply, got `{res}`"
        )));
    }
    let cur_pos: i32 = parts[1].trim().parse().map_err(|_| {
        TetherError::Protocol(format!("invalid focus cur_pos `{}` in `{res}`", parts[1]))
    })?;
    let max_pos: i32 = parts[2].trim().parse().map_err(|_| {
        TetherError::Protocol(format!("invalid focus max_pos `{}` in `{res}`", parts[2]))
    })?;
    if max_pos <= 0 || cur_pos < 0 || cur_pos > max_pos {
        return Err(TetherError::Protocol(format!(
            "focus readback out of bounds: cur={cur_pos}, max={max_pos}"
        )));
    }
    Ok(FocusStepReply { cur_pos, max_pos })
}

/// Parses `ok,<x>,<y>` (`%s,%hd,%hd`) from `mode=camctrl&type=touch_trace`.
pub fn parse_touch_trace_reply(body: &str) -> Result<TouchTraceReply, TetherError> {
    let res = parse_camrply_result(body)?;
    let parts: Vec<&str> = res.split(',').collect();
    if parts[0] != "ok" {
        return Err(TetherError::DeviceRejected {
            code: 0,
            message: format!("cam.cgi touch_trace rejected: `{res}`"),
        });
    }
    if parts.len() != 3 {
        return Err(TetherError::Protocol(format!(
            "expected 3 fields `ok,<x>,<y>` in touch_trace reply, got `{res}`"
        )));
    }
    let x: i16 = parts[1]
        .trim()
        .parse()
        .map_err(|_| TetherError::Protocol(format!("invalid touch_trace x in `{res}`")))?;
    let y: i16 = parts[2]
        .trim()
        .parse()
        .map_err(|_| TetherError::Protocol(format!("invalid touch_trace y in `{res}`")))?;
    let max = i16::try_from(TOUCH_GRID_MAX).unwrap_or(1_000);
    if !(0..=max).contains(&x) || !(0..=max).contains(&y) {
        return Err(TetherError::Protocol(format!(
            "touch_trace coordinate ({x}, {y}) outside 0..={TOUCH_GRID_MAX}"
        )));
    }
    Ok(TouchTraceReply { x, y })
}

/// Parses the 12-field CSV reply from `mode=getinfo&type=lens`
/// (`ok,%d/%d,%d/%d,%d/%d,%d/%d,%d,%s,%d,%d,%s,%d/%d,%s`).
pub fn parse_lens_info_csv(body: &str) -> Result<LensInfoReply, TetherError> {
    let res = parse_camrply_result(body)?;
    let parts: Vec<&str> = res.split(',').collect();
    if parts[0] != "ok" {
        return Err(TetherError::DeviceRejected {
            code: 0,
            message: format!("cam.cgi getinfo&type=lens rejected: `{res}`"),
        });
    }
    if parts.len() != LENS_INFO_FIELD_COUNT {
        return Err(TetherError::Protocol(format!(
            "expected {LENS_INFO_FIELD_COUNT} CSV fields in lens info, got {}",
            parts.len()
        )));
    }
    let parse_i32 = |idx: usize| -> Result<i32, TetherError> {
        parts[idx].trim().parse::<i32>().map_err(|_| {
            TetherError::Protocol(format!(
                "invalid integer at lens info field {idx}: `{}`",
                parts[idx]
            ))
        })
    };
    Ok(LensInfoReply {
        rationals: [
            parse_rational(parts[1], 1)?,
            parse_rational(parts[2], 2)?,
            parse_rational(parts[3], 3)?,
            parse_rational(parts[4], 4)?,
        ],
        focal_code: parse_i32(5)?,
        flag_a: parts[6].trim().to_string(),
        range_min: parse_i32(7)?,
        range_max: parse_i32(8)?,
        flag_b: parts[9].trim().to_string(),
        trailing_rational: parse_rational(parts[10], 10)?,
        flag_c: parts[11].trim().to_string(),
    })
}

/// Parses `mode=getstate` XML and maps discrete `<batt>bars/max</batt>`
/// conservatively to a lower-bound SOC percentage (`0/3 -> 0%`, `1/3 -> 1%`,
/// `2/3 -> 33%`, `3/3 -> 66%`).
pub fn parse_state_reply(body: &str) -> Result<CamStateReply, TetherError> {
    parse_ok_reply(body)?;
    let batt_raw = extract_xml_tag(body, "batt").ok_or_else(|| {
        TetherError::Protocol("cam.cgi getstate reply missing <batt> tag".to_string())
    })?;
    let (bars_s, max_s) = batt_raw.split_once('/').ok_or_else(|| {
        TetherError::Protocol(format!("invalid <batt> format `{batt_raw}` (expected n/m)"))
    })?;
    let batt_bars: u8 = bars_s
        .trim()
        .parse()
        .map_err(|_| TetherError::Protocol(format!("invalid <batt> bars `{batt_raw}`")))?;
    let batt_max_bars: u8 = max_s
        .trim()
        .parse()
        .map_err(|_| TetherError::Protocol(format!("invalid <batt> max `{batt_raw}`")))?;
    if batt_max_bars == 0 || batt_bars > batt_max_bars {
        return Err(TetherError::Protocol(format!(
            "out-of-range <batt> value `{batt_raw}`"
        )));
    }
    let battery_soc_pct = if batt_bars == 0 {
        0
    } else {
        (((u16::from(batt_bars) - 1) * 100) / u16::from(batt_max_bars)).max(1) as u8
    };
    let remain_capacity = match extract_xml_tag(body, "remaincapacity") {
        Some(v) if !v.is_empty() => Some(
            v.parse::<u32>()
                .map_err(|_| TetherError::Protocol(format!("invalid <remaincapacity> `{v}`")))?,
        ),
        _ => None,
    };
    Ok(CamStateReply {
        batt_bars,
        batt_max_bars,
        battery_soc_pct,
        cam_mode: extract_xml_tag(body, "cammode").map(str::to_string),
        remain_capacity,
        sd_write_protect: extract_xml_tag(body, "sdwriteprotect").map(str::to_string),
    })
}

/// Parses `mode=getinfo&type=capability` XML.
pub fn parse_capability_reply(body: &str) -> Result<CamCapabilityReply, TetherError> {
    parse_ok_reply(body)?;
    Ok(CamCapabilityReply {
        comm_proto_ver: extract_xml_tag(body, "comm_proto_ver").map(str::to_string),
        oneshot_af_advertised: body.contains("oneshot_af_enable"),
    })
}

/// Parses a single Panasonic Lumix `startstream` UDP MJPEG datagram.
pub fn parse_udp_mjpeg_frame(datagram: &[u8]) -> Result<UdpMjpegFrame<'_>, TetherError> {
    if datagram.len() < UDP_MJPEG_FIXED_HEADER_LEN {
        return Err(TetherError::Protocol(format!(
            "UDP MJPEG datagram truncated: {} B < {UDP_MJPEG_FIXED_HEADER_LEN} B fixed header",
            datagram.len()
        )));
    }
    let fixed_header: &[u8; UDP_MJPEG_FIXED_HEADER_LEN] = datagram[..UDP_MJPEG_FIXED_HEADER_LEN]
        .try_into()
        .map_err(|_| TetherError::Protocol("UDP MJPEG fixed header slice error".to_string()))?;
    let tlv_len = usize::from(u16::from_be_bytes([
        fixed_header[UDP_MJPEG_TLV_LEN_OFFSET],
        fixed_header[UDP_MJPEG_TLV_LEN_OFFSET + 1],
    ]));
    let jpeg_offset = UDP_MJPEG_FIXED_HEADER_LEN + tlv_len;
    if datagram.len() < jpeg_offset.saturating_add(4) {
        return Err(TetherError::Protocol(format!(
            "UDP MJPEG datagram truncated: {} B < header+TLV+JPEG minimum {} B",
            datagram.len(),
            jpeg_offset.saturating_add(4)
        )));
    }
    let tlv_metadata = &datagram[UDP_MJPEG_FIXED_HEADER_LEN..jpeg_offset];
    let jpeg = &datagram[jpeg_offset..];
    if !jpeg.starts_with(&[0xFF, 0xD8]) {
        return Err(TetherError::Protocol(format!(
            "UDP MJPEG missing 0xFFD8 SOI marker at offset {jpeg_offset}"
        )));
    }
    if !jpeg.ends_with(&[0xFF, 0xD9]) {
        return Err(TetherError::Protocol(
            "UDP MJPEG missing trailing 0xFFD9 EOI marker".to_string(),
        ));
    }
    Ok(UdpMjpegFrame {
        fixed_header,
        tlv_metadata,
        jpeg_offset,
        jpeg,
        dimensions: parse_jpeg_sof_dimensions(jpeg),
    })
}

/// Configuration for [`PanasonicWifiTransport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PanasonicWifiConfig {
    pub udp_port: u16,
    pub live_view_size: LiveViewSize,
    /// Single `normal`-speed step used to seed `position_steps` on MF entry.
    pub sync_step: FocusStepCmd,
    /// When `true` (default), `probe()` enters MF and executes the 1-step sync
    /// so `GuardedTransport::connect` sees a real `position_steps` immediately.
    pub sync_on_probe: bool,
    /// Minimum remaining step error before choosing `*-fast` over `*-normal`.
    pub fast_step_threshold: u32,
    /// Hard cap on `cam.cgi` focus-step requests issued inside one `step_to`.
    pub max_step_commands: u16,
    /// Safe nominal temperature sentinel (`0.1 C`) because `getstate` omits die
    /// temperature; paired with conservative `SafetyLimits::max_duty_ms`.
    pub nominal_temp_deci_c: i16,
}

impl Default for PanasonicWifiConfig {
    fn default() -> Self {
        Self {
            udp_port: DEFAULT_STREAM_UDP_PORT,
            live_view_size: LiveViewSize::Vga,
            sync_step: FocusStepCmd::WideNormal,
            sync_on_probe: true,
            fast_step_threshold: 24,
            max_step_commands: 128,
            nominal_temp_deci_c: 250,
        }
    }
}

impl PanasonicWifiConfig {
    pub fn validate(&self) -> Result<(), TetherError> {
        if self.udp_port < MIN_STREAM_UDP_PORT {
            return Err(TetherError::InvalidArgument(format!(
                "udp_port {} below {MIN_STREAM_UDP_PORT}",
                self.udp_port
            )));
        }
        if !self.sync_step.is_normal() {
            return Err(TetherError::InvalidArgument(
                "sync_step must be tele-normal or wide-normal (never fast)".to_string(),
            ));
        }
        if self.fast_step_threshold == 0 || self.max_step_commands == 0 {
            return Err(TetherError::InvalidArgument(
                "fast_step_threshold and max_step_commands must be >= 1".to_string(),
            ));
        }
        Ok(())
    }
}

/// Zero-flash [`TetherTransport`] adapter over Panasonic Lumix stock Wi-Fi
/// `cam.cgi` + UDP MJPEG live view.
pub struct PanasonicWifiTransport<C: CamCgiClient> {
    client: C,
    config: PanasonicWifiConfig,
    profile: CameraHilProfile,
    active_lens_id: String,
    active_lens_info: Option<LensInfoReply>,
    comm_proto_ver: Option<String>,
    in_mf: bool,
    streaming: bool,
    touch_af_active: bool,
    position_synced: bool,
    position_steps: i32,
    device_max_steps: Option<i32>,
    last_dir: i8,
    f_number: f64,
    frame_seq: u64,
    capture_seq: u64,
    cumulative_coil_ms: u64,
    shutter_actuations: u32,
}

impl<C: CamCgiClient> PanasonicWifiTransport<C> {
    pub fn new(
        body: PanasonicGmBody,
        client: C,
        config: PanasonicWifiConfig,
    ) -> Result<Self, TetherError> {
        config.validate()?;
        let profile = CameraHilProfile::builtin(body.profile_id())?;
        let active_lens_id = profile.caps.lens.lens_id.clone();
        let f_number = profile.caps.lens.min_f_number;
        Ok(Self {
            client,
            config,
            profile,
            active_lens_id,
            active_lens_info: None,
            comm_proto_ver: None,
            in_mf: false,
            streaming: false,
            touch_af_active: false,
            position_synced: false,
            position_steps: 0,
            device_max_steps: None,
            last_dir: 0,
            f_number,
            frame_seq: 0,
            capture_seq: 0,
            cumulative_coil_ms: 0,
            shutter_actuations: 0,
        })
    }

    pub const fn is_position_synced(&self) -> bool {
        self.position_synced
    }

    pub fn comm_proto_ver(&self) -> Option<&str> {
        self.comm_proto_ver.as_deref()
    }

    /// Enters `mf` mode and executes a single `normal`-speed focus step to seed
    /// `(position_steps, device_max_steps)` from `ok,<cur>,<max>`.
    pub fn sync_focus_position(&mut self) -> Result<FocusStepReply, TetherError> {
        self.ensure_mf()?;
        let t0 = self.client.now_ms();
        let body = self.send(CamCgiCommand::FocusStep(self.config.sync_step))?;
        let reply = parse_focus_step_reply(&body)?;
        let dt = self.client.now_ms().saturating_sub(t0).max(1);
        self.cumulative_coil_ms = self.cumulative_coil_ms.saturating_add(dt);
        self.position_steps = reply.cur_pos;
        self.device_max_steps = Some(reply.max_pos);
        self.position_synced = true;
        Ok(reply)
    }

    /// Sends a `touch_trace` drag event (`start|continue|stop`) on `0..=1000`.
    pub fn touch_trace(
        &mut self,
        phase: TouchTracePhase,
        point: TouchPoint,
    ) -> Result<TouchTraceReply, TetherError> {
        let body = self.send(CamCgiCommand::TouchTrace { phase, point })?;
        let reply = parse_touch_trace_reply(&body)?;
        self.touch_af_active = !matches!(phase, TouchTracePhase::Stop);
        Ok(reply)
    }

    /// Cancels an active touch-AF point.
    pub fn touch_af_cancel(&mut self) -> Result<(), TetherError> {
        let body = self.send(CamCgiCommand::TouchAfCancel)?;
        parse_ok_reply(&body)?;
        self.touch_af_active = false;
        Ok(())
    }

    fn send(&mut self, cmd: CamCgiCommand) -> Result<String, TetherError> {
        let query = cmd.to_query()?;
        let rsp = self.client.get_cam_cgi(&query)?;
        Ok(rsp.ensure_ok(&query)?.to_string())
    }

    fn ensure_mf(&mut self) -> Result<(), TetherError> {
        if !self.in_mf {
            let body = self.send(CamCgiCommand::SetFocusMode(FocusMode::Mf))?;
            parse_ok_reply(&body)?;
            self.in_mf = true;
        }
        Ok(())
    }

    fn resolve_lens_id(&self, info: &LensInfoReply) -> String {
        if info.range_min == 12 && info.range_max == 32 {
            if let Some(id) = match info.focal_code {
                12 => Some("panasonic_h_fs12032_12mm"),
                20 => Some("panasonic_h_fs12032_20mm"),
                21 => Some("panasonic_h_fs12032_21mm"),
                32 => Some("panasonic_h_fs12032_32mm"),
                _ => None,
            } {
                return id.to_string();
            }
        }
        if let Some(prev) = &self.active_lens_info {
            if prev == info {
                return self.active_lens_id.clone();
            }
            let fp = crc32fast::hash(info.to_csv().as_bytes());
            return format!("{}@changed-{fp:08x}", self.active_lens_id);
        }
        self.active_lens_id.clone()
    }

    fn read_health(&mut self, check_lens: bool) -> Result<DeviceHealth, TetherError> {
        let state_body = self.send(CamCgiCommand::GetState)?;
        let state = parse_state_reply(&state_body)?;
        let attached_lens_id = if check_lens {
            let lens_body = self.send(CamCgiCommand::GetLensInfo)?;
            let lens_info = parse_lens_info_csv(&lens_body)?;
            match &self.active_lens_info {
                Some(prev) if prev == &lens_info => self.active_lens_id.clone(),
                Some(_) => {
                    let candidate = self.resolve_lens_id(&lens_info);
                    if candidate == self.active_lens_id {
                        let fp = crc32fast::hash(lens_info.to_csv().as_bytes());
                        format!("{}@changed-{fp:08x}", self.active_lens_id)
                    } else {
                        candidate
                    }
                }
                None => self.active_lens_id.clone(),
            }
        } else {
            self.active_lens_id.clone()
        };

        Ok(DeviceHealth {
            device_ts_ms: self.client.now_ms(),
            temp_deci_c: self.config.nominal_temp_deci_c,
            battery_soc_pct: state.battery_soc_pct,
            position_steps: self.position_steps,
            cumulative_coil_ms: self.cumulative_coil_ms,
            shutter_actuations: self.shutter_actuations,
            flash_write_count: 0,
            active_slot: ControllerSlot::Stock,
            watchdog_reverts: 0,
            model_generation: 0,
            tune_generation: 0,
            attached_lens_id,
            ibis_active: false,
        })
    }
}

impl<C: CamCgiClient> TetherTransport for PanasonicWifiTransport<C> {
    fn probe(&mut self) -> Result<DeviceCaps, TetherError> {
        let rec = self.send(CamCgiCommand::RecMode)?;
        parse_ok_reply(&rec)?;

        let cap_body = self.send(CamCgiCommand::GetCapability)?;
        let cap_reply = parse_capability_reply(&cap_body)?;
        self.comm_proto_ver = cap_reply.comm_proto_ver;

        let lens_body = self.send(CamCgiCommand::GetLensInfo)?;
        let lens_info = parse_lens_info_csv(&lens_body)?;
        let resolved_id = self.resolve_lens_id(&lens_info);
        if let Some(lp) = self.profile.safety.lens_table.get(&resolved_id) {
            self.profile.caps.lens = lp.to_attached_info();
            self.f_number = lp.min_f_number;
        } else {
            self.profile.caps.lens.lens_id = resolved_id.clone();
        }
        self.active_lens_id = resolved_id;
        self.active_lens_info = Some(lens_info);

        let lv_body = self.send(CamCgiCommand::SetLiveViewSize(self.config.live_view_size))?;
        parse_ok_reply(&lv_body)?;
        let (lv_w, lv_h) = self.config.live_view_size.nominal_dimensions_4_3();
        self.profile.caps.lv_width_px = lv_w;
        self.profile.caps.lv_height_px = lv_h;

        let mut caps = self.profile.caps.clone();
        if self.config.sync_on_probe && !self.position_synced {
            let sync = self.sync_focus_position()?;
            caps.lens.pos_max_steps = caps.lens.pos_max_steps.min(sync.max_pos);
        } else if let Some(dev_max) = self.device_max_steps {
            caps.lens.pos_max_steps = caps.lens.pos_max_steps.min(dev_max);
        }
        Ok(caps)
    }

    fn health(&mut self) -> Result<DeviceHealth, TetherError> {
        self.read_health(true)
    }

    fn heartbeat(&mut self, _ttl_ms: u32) -> Result<DeviceHealth, TetherError> {
        self.read_health(true)
    }

    fn step_to(
        &mut self,
        target_steps: i32,
        max_velocity_sps: u32,
    ) -> Result<StepReceipt, TetherError> {
        if target_steps < 0 {
            return Err(TetherError::InvalidArgument(format!(
                "cam.cgi focus target {target_steps} must be >= 0"
            )));
        }
        let t0 = self.client.now_ms();
        if !self.position_synced {
            self.sync_focus_position()?;
        } else {
            self.ensure_mf()?;
        }
        let dev_max = self
            .device_max_steps
            .unwrap_or(self.profile.caps.lens.pos_max_steps);
        if target_steps > dev_max {
            return Err(TetherError::InvalidArgument(format!(
                "cam.cgi focus target {target_steps} exceeds device max_pos {dev_max}"
            )));
        }

        let start_pos = self.position_steps;
        let mut cur = start_pos;
        let mut stepped_back_once = false;
        let mut issued = 0u16;
        let allow_fast = max_velocity_sps >= self.profile.caps.lens.cold_max_velocity_sps;

        while cur != target_steps {
            if issued >= self.config.max_step_commands {
                return Err(TetherError::Protocol(format!(
                    "cam.cgi step_to did not converge to {target_steps} within {} commands (at {cur})",
                    self.config.max_step_commands
                )));
            }
            let err = i64::from(target_steps) - i64::from(cur);
            let use_fast =
                allow_fast && err.unsigned_abs() >= u64::from(self.config.fast_step_threshold);
            let cmd = match (err > 0, use_fast) {
                (true, true) => FocusStepCmd::WideFast,
                (true, false) => FocusStepCmd::WideNormal,
                (false, true) => FocusStepCmd::TeleFast,
                (false, false) => FocusStepCmd::TeleNormal,
            };
            let body = self.send(CamCgiCommand::FocusStep(cmd))?;
            let reply = parse_focus_step_reply(&body)?;
            issued += 1;
            self.device_max_steps = Some(reply.max_pos);

            if reply.cur_pos == cur {
                // Clamped at physical/firmware endstop.
                break;
            }
            let next_err = i64::from(target_steps) - i64::from(reply.cur_pos);
            let crossed = (err > 0 && next_err < 0) || (err < 0 && next_err > 0);
            cur = reply.cur_pos;
            if cmd.is_normal() && crossed {
                if stepped_back_once || next_err.unsigned_abs() <= err.unsigned_abs() {
                    break;
                }
                stepped_back_once = true;
            }
        }

        self.position_steps = cur;
        let end_ts = self.client.now_ms();
        let direction: i8 = match cur.cmp(&start_pos) {
            core::cmp::Ordering::Greater => 1,
            core::cmp::Ordering::Less => -1,
            core::cmp::Ordering::Equal => 0,
        };
        let reversed = direction != 0 && self.last_dir != 0 && direction != self.last_dir;
        if direction != 0 {
            self.last_dir = direction;
        }
        let drive_ms = if issued == 0 {
            0.0
        } else {
            (end_ts.saturating_sub(t0) as f64).max(self.profile.settle_ms)
        };
        self.cumulative_coil_ms = self
            .cumulative_coil_ms
            .saturating_add(drive_ms.ceil() as u64);
        let energy_mj = (self.profile.actuator_drive_mw * drive_ms) / 1_000.0;

        Ok(StepReceipt {
            start_pos_steps: start_pos,
            final_pos_steps: cur,
            applied_velocity_sps: max_velocity_sps,
            direction,
            drive_ms,
            energy_mj,
            reversed,
            device_ts_ms: end_ts,
        })
    }

    fn set_aperture(&mut self, f_number: f64) -> Result<f64, TetherError> {
        if !f_number.is_finite() || f_number <= 0.5 {
            return Err(TetherError::InvalidArgument(format!(
                "invalid aperture f/{f_number}"
            )));
        }
        let av_256 = (512.0 * f_number.log2()).round() as i32;
        let body = self.send(CamCgiCommand::SetApertureAv256(av_256))?;
        parse_ok_reply(&body)?;
        self.f_number = f_number;
        Ok(f_number)
    }

    fn capture_snapshot(&mut self) -> Result<LiveSnapshot, TetherError> {
        if !self.streaming {
            let body = self.send(CamCgiCommand::StartStream {
                udp_port: self.config.udp_port,
            })?;
            parse_ok_reply(&body)?;
            self.streaming = true;
        }
        let datagram = self.client.recv_liveview_datagram(self.config.udp_port)?;
        let frame = parse_udp_mjpeg_frame(&datagram)?;
        let (fallback_w, fallback_h) = self.config.live_view_size.nominal_dimensions_4_3();
        let (width_px, height_px) = frame
            .dimensions
            .map(|(w, h)| (u32::from(w), u32::from(h)))
            .unwrap_or((fallback_w, fallback_h));

        let metrics = match self.client.decode_jpeg_luma(frame.jpeg)? {
            Some(decoded) => compute_luma_metrics(&decoded)?,
            None => LumaMetrics::default(),
        };

        self.frame_seq = self.frame_seq.saturating_add(1);
        Ok(LiveSnapshot {
            commanded_pos_steps: self.position_steps,
            live_view: LiveViewObs {
                frame_id: self.frame_seq,
                device_ts_ms: self.client.now_ms(),
                width_px,
                height_px,
                mtf50_cpp: metrics.mtf50_cpp,
                tenengrad: metrics.tenengrad,
                contrast: metrics.contrast,
                mean_luma: metrics.mean_luma,
                noise_sigma_adu: 0.0,
                saturated_frac: metrics.saturated_frac,
                exposure_us: 0,
                gain_iso: 0,
                f_number: self.f_number,
                ev: 0.0,
                imu_gyro_rad_s: None,
                luma_patch: metrics.luma_patch,
            },
            phase: None,
            trace: None,
        })
    }

    fn capture_raw_still(&mut self) -> Result<RawStillAnchor, TetherError> {
        let body = self.send(CamCgiCommand::Capture)?;
        parse_ok_reply(&body)?;
        self.shutter_actuations = self.shutter_actuations.saturating_add(1);
        self.capture_seq = self.capture_seq.saturating_add(1);
        // `cam.cgi` `capture` triggers an SD-card save only; RW2 transfer runs
        // separately over HTTP/DLNA, so `is_native_raw` stays honestly `false`.
        Ok(RawStillAnchor {
            capture_id: self.capture_seq,
            position_steps: self.position_steps,
            raw_mtf50_cpp: 0.0,
            f_number: self.f_number,
            exposure_us: 0,
            gain_iso: 0,
            cfa_kind: ColorFilterKind::Bayer2x2,
            is_native_raw: false,
            shutter_actuated: true,
            exif_af_tags: Vec::new(),
            raw_sha256: hex::encode(Sha256::digest(body.as_bytes())),
        })
    }

    fn hot_swap(&mut self, _payload: &HotSwapPayload) -> Result<HotSwapReceipt, TetherError> {
        Err(TetherError::UnsupportedCapability {
            op: "hot_swap",
            required: TetherTier::Tier1RamAgent,
            actual: TetherTier::Tier0Stock,
        })
    }

    fn bench_model(&mut self, _req: &BenchRequest) -> Result<BenchReceipt, TetherError> {
        Err(TetherError::UnsupportedCapability {
            op: "bench_model",
            required: TetherTier::Tier1RamAgent,
            actual: TetherTier::Tier0Stock,
        })
    }

    fn set_controller_slot(&mut self, slot: ControllerSlot) -> Result<ControllerSlot, TetherError> {
        match slot {
            ControllerSlot::Stock => Ok(ControllerSlot::Stock),
            ControllerSlot::Candidate => Err(TetherError::UnsupportedCapability {
                op: "set_controller_slot(candidate)",
                required: TetherTier::Tier2LiveLoop,
                actual: TetherTier::Tier0Stock,
            }),
        }
    }

    fn run_af_trial(&mut self, req: &TrialRequest) -> Result<TrialOutcome, TetherError> {
        let pt = TouchPoint::from_norm(req.roi_x_norm, req.roi_y_norm)?;
        let initial_pos = self.position_steps;
        let t0 = self.client.now_ms();

        let touch_body = self.send(CamCgiCommand::TouchAf(pt))?;
        parse_ok_reply(&touch_body)?;
        self.touch_af_active = true;

        let af_body = self.send(CamCgiCommand::OneShotAf)?;
        let converged = match parse_ok_reply(&af_body) {
            Ok(()) => true,
            Err(TetherError::DeviceRejected { .. }) => false,
            Err(other) => return Err(other),
        };
        // Native 240 Hz CDAF moved the lens without returning a step count.
        self.position_synced = false;

        let lock_latency_ms = self.client.now_ms().saturating_sub(t0) as f64;
        let snap = self.capture_snapshot()?;
        let mut shutter_used = false;
        if req.capture_raw_still {
            let _ = self.capture_raw_still()?;
            shutter_used = true;
        }

        let active_coil_ms = lock_latency_ms.max(0.0);
        self.cumulative_coil_ms = self
            .cumulative_coil_ms
            .saturating_add(active_coil_ms.ceil() as u64);
        let energy_mj = (self.profile.actuator_drive_mw * active_coil_ms) / 1_000.0;

        Ok(TrialOutcome {
            slot: ControllerSlot::Stock,
            scene_index: req.scene_index,
            initial_pos_steps: initial_pos,
            final_pos_steps: self.position_steps,
            converged,
            lock_latency_ms,
            lock_mtf50_cpp: snap.live_view.mtf50_cpp,
            reference_peak_mtf50_cpp: snap.live_view.mtf50_cpp,
            move_count: 1,
            reversal_count: 0,
            active_coil_ms,
            energy_mj,
            f_number: self.f_number,
            ev: snap.live_view.ev,
            shutter_used,
            trace_crc32: None,
        })
    }

    fn revert_to_stock(&mut self) -> Result<DeviceHealth, TetherError> {
        if self.streaming {
            let body = self.send(CamCgiCommand::StopStream)?;
            parse_ok_reply(&body)?;
            self.streaming = false;
        }
        if self.touch_af_active {
            let _ = self.touch_af_cancel();
        }
        let body = self.send(CamCgiCommand::SetFocusMode(FocusMode::Afs))?;
        parse_ok_reply(&body)?;
        self.in_mf = false;
        self.position_synced = false;
        self.read_health(false)
    }
}

fn extract_xml_tag<'a>(xml: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = xml.find(&open)? + open.len();
    let end = xml[start..].find(&close)? + start;
    Some(xml[start..end].trim())
}

fn parse_rational(raw: &str, idx: usize) -> Result<LensRational, TetherError> {
    let (num_s, den_s) = raw.trim().split_once('/').ok_or_else(|| {
        TetherError::Protocol(format!(
            "expected rational num/den at lens field {idx}: `{raw}`"
        ))
    })?;
    let num: i32 = num_s.trim().parse().map_err(|_| {
        TetherError::Protocol(format!("invalid numerator at lens field {idx}: `{raw}`"))
    })?;
    let den: i32 = den_s.trim().parse().map_err(|_| {
        TetherError::Protocol(format!("invalid denominator at lens field {idx}: `{raw}`"))
    })?;
    if den == 0 {
        return Err(TetherError::Protocol(format!(
            "zero denominator at lens field {idx}: `{raw}`"
        )));
    }
    Ok(LensRational { num, den })
}

fn parse_jpeg_sof_dimensions(jpeg: &[u8]) -> Option<(u16, u16)> {
    let mut i = 2usize; // skip 0xFFD8 SOI
    while i + 4 <= jpeg.len() {
        if jpeg[i] != 0xFF {
            return None;
        }
        while i < jpeg.len() && jpeg[i] == 0xFF {
            i += 1;
        }
        let marker = *jpeg.get(i)?;
        i += 1;
        if marker == 0xD9 || marker == 0xDA {
            return None;
        }
        if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        let seg_len = usize::from(u16::from_be_bytes([*jpeg.get(i)?, *jpeg.get(i + 1)?]));
        if seg_len < 2 || i + seg_len > jpeg.len() {
            return None;
        }
        if (marker == 0xC0 || marker == 0xC2) && seg_len >= 7 {
            let height = u16::from_be_bytes([jpeg[i + 3], jpeg[i + 4]]);
            let width = u16::from_be_bytes([jpeg[i + 5], jpeg[i + 6]]);
            if width > 0 && height > 0 {
                return Some((width, height));
            }
            return None;
        }
        i += seg_len;
    }
    None
}

#[derive(Default)]
struct LumaMetrics {
    mtf50_cpp: f64,
    tenengrad: f64,
    contrast: f64,
    mean_luma: f64,
    saturated_frac: f64,
    luma_patch: Vec<u8>,
}

fn compute_luma_metrics(frame: &DecodedLumaFrame) -> Result<LumaMetrics, TetherError> {
    let w = frame.width_px as usize;
    let h = frame.height_px as usize;
    let expected = w.checked_mul(h).ok_or_else(|| {
        TetherError::Protocol("decoded luma frame dimensions overflow".to_string())
    })?;
    if expected == 0 || frame.luma.len() != expected {
        return Err(TetherError::Protocol(format!(
            "decoded luma length {} != {w}x{h}",
            frame.luma.len()
        )));
    }
    let mut sum = 0.0_f64;
    let mut min_v = 255u8;
    let mut max_v = 0u8;
    let mut sat = 0usize;
    for &px in &frame.luma {
        sum += f64::from(px) / 255.0;
        min_v = min_v.min(px);
        max_v = max_v.max(px);
        if px >= 254 {
            sat += 1;
        }
    }
    let n = expected as f64;
    let mean_luma = sum / n;
    let saturated_frac = sat as f64 / n;
    let lo = f64::from(min_v) / 255.0;
    let hi = f64::from(max_v) / 255.0;
    let contrast = if hi + lo > 1e-9 {
        ((hi - lo) / (hi + lo)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let tenengrad = if w >= 3 && h >= 3 {
        let mut acc = 0.0_f64;
        let at = |x: usize, y: usize| f64::from(frame.luma[y * w + x]) / 255.0;
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let gx = -at(x - 1, y - 1) + at(x + 1, y - 1) - 2.0 * at(x - 1, y)
                    + 2.0 * at(x + 1, y)
                    - at(x - 1, y + 1)
                    + at(x + 1, y + 1);
                let gy = -at(x - 1, y - 1) - 2.0 * at(x, y - 1) - at(x + 1, y - 1)
                    + at(x - 1, y + 1)
                    + 2.0 * at(x, y + 1)
                    + at(x + 1, y + 1);
                acc += gx * gx + gy * gy;
            }
        }
        acc / ((w - 2) * (h - 2)) as f64
    } else {
        0.0
    };
    let mtf50_cpp = (0.5 * (tenengrad / (tenengrad + 1.0))).clamp(0.0, 0.5);
    let patch = if frame.luma.len() <= 256 {
        frame.luma.clone()
    } else {
        frame.luma[..256].to_vec()
    };
    Ok(LumaMetrics {
        mtf50_cpp,
        tenengrad,
        contrast,
        mean_luma,
        saturated_frac,
        luma_patch: patch,
    })
}
