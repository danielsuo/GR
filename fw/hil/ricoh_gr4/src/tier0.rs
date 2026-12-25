//! Clean-room Ricoh GR IV `v1.21` Tier-0 stock `webapid` + `camctld` bridge.
//!
//! Covers stock S1 focus trigger, zero-shutter-wear MJPEG/PGM live-view fetch +
//! Tenengrad/MTF50 sharpness extraction, S2 DNG capture + download, clean-room
//! TIFF/DNG IFD0 `0xC634` (`DNGPrivateData`, `"RICOH\0"` MakerNote sub-IFD) AF tag
//! extraction, and Core 3 `camctld` `/tmp/server.sock` UNIX domain socket framing.
//!
//! Transport boundary discipline:
//! - Uses an injected [`WebApiHttpClient`] trait (no raw TCP sockets, custom HTTP/1.1,
//!   or shelled-out `curl`), so production hosts plug in a standard HTTP client crate
//!   while CI/QEMU tests verify every route, payload, error path, and MakerNote decode
//!   deterministically.
//! - Uses `std::os::unix::net::UnixStream` (read/write timeouts enforced) for local
//!   Core 3 `camctld` (`/tmp/server.sock`) transport.
//! - `[BENCH-VERIFY]`: exact `camctld` `/tmp/server.sock` binary command opcodes,
//!   exact JSON/form field encoding for `POST /v1/lens/focus` (`pos=50,50`) and
//!   `PUT /v1/params/camera` (`av`) vs `PUT /v1/params/lens` (`focus_setting` only),
//!   and internal field layouts inside the binary-verified Ricoh `0xC634` active tags
//!   (`0x000D SHORT[1]`, `0x0047 SBYTE[1]`, `0x005D UNDEF[4]`, `0x023C UNDEF[2644]`,
//!   `0x040A UNDEF[1904]` @ `0x53B7_5700`, `m_HybridAfInfo` @ `0x53ED_EFD4`) require
//!   live GR IV `v1.21` body capture.

use std::io::{Read, Write};
use std::path::Path;
use std::time::{Duration, Instant};

use gr_af_hil::{
    CameraHilProfile, CapabilityFlags, ColorFilterKind, ControllerSlot, DeviceCaps, DeviceHealth,
    LiveSnapshot, LiveViewObs, RawStillAnchor, TetherError, TetherTier, TetherTransport,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::manifest::assert_zero_flash_path;
pub use crate::manifest::GR4_CORE3_CAMCTLD_SOCK;

/// Stock Core 3 `webapid` route constants (aligned with [`crate::manifest::Gr4Tier0BridgeSpec::v121`]).
pub const WEBAPI_PROPS_ROUTE: &str = "/v1/props";
/// `[BENCH-VERIFY]`: exposure parameter route for aperture (`av`); `PUT /v1/params/lens`
/// (`WEBAPI_LENS_PARAMS_ROUTE`) exposes `focus_setting` only (no MF pulse setter on stock).
pub const WEBAPI_PARAMS_ROUTE: &str = "/v1/params/camera";
/// Binary-verified lens parameter route (`focus_setting` only; no MF pulse setter on stock `v1.21`).
pub const WEBAPI_LENS_PARAMS_ROUTE: &str = "/v1/params/lens";
/// Binary-verified S1 focus route (`ReleaseOption::Create(0, true, x, y, false)`, default `pos=50,50` @ `0x69192`).
pub const WEBAPI_FOCUS_ROUTE: &str = "/v1/lens/focus";
pub const WEBAPI_LIVEVIEW_ROUTE: &str = "/v1/liveview";
pub const WEBAPI_SHOOT_ROUTE: &str = "/v1/camera/shoot";
pub const WEBAPI_PHOTOS_PREFIX: &str = "/v1/photos/";

/// Binary-verified TIFF/DNG IFD0 tag `0xC634` (`DNGPrivateData` @ `0x5381_1FC8`) carrying `"RICOH\0"`.
pub const TIFF_TAG_DNG_PRIVATE_DATA: u16 = 0xC634;
/// Binary-verified active Ricoh `0xC634` MakerNote sub-IFD tags (`A7RTOS` @ `0x53B7_5700`).
/// Semantics and internal byte layouts of each tag are `[BENCH-VERIFY]` against live GR IV DNGs.
pub const RICOH_MN_TAG_000D: u16 = 0x000D; // SHORT[1]
pub const RICOH_MN_TAG_0047: u16 = 0x0047; // SBYTE[1]
pub const RICOH_MN_TAG_005D: u16 = 0x005D; // UNDEF[4]
/// `UNDEF[2644]` block (2,644 B buffer cleared @ `0x5360_EEBC` near `m_HybridAfInfo` @ `0x53ED_EFD4`).
pub const RICOH_MN_TAG_HYBRID_AF_023C: u16 = 0x023C;
pub const RICOH_MN_HYBRID_AF_023C_LEN: usize = 2_644;
/// `UNDEF[1904]` block (1,904 B buffer cleared @ `0x5360_EED0` near `m_HybridAfInfo` @ `0x53ED_EFD4`).
pub const RICOH_MN_TAG_HYBRID_AF_040A: u16 = 0x040A;
pub const RICOH_MN_HYBRID_AF_040A_LEN: usize = 1_904;

/// Minimal typed HTTP response returned by an injected [`WebApiHttpClient`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebApiResponse {
    pub status: u16,
    pub body: Vec<u8>,
}

impl WebApiResponse {
    pub fn ensure_ok(&self, route: &str) -> Result<&[u8], TetherError> {
        if (200..300).contains(&self.status) {
            Ok(&self.body)
        } else {
            Err(TetherError::DeviceRejected {
                code: self.status,
                message: format!("stock webapid {route} returned HTTP {}", self.status),
            })
        }
    }
}

/// Injected HTTP client seam for stock Core 3 `webapid` (`192.168.0.1:80` over 5 GHz
/// 11ax or `127.0.0.1:80` on Core 3 Linux). Zero raw TCP sockets or custom HTTP/1.1.
pub trait WebApiHttpClient: Send {
    fn get(&mut self, route: &str) -> Result<WebApiResponse, TetherError>;
    fn put_json(&mut self, route: &str, json_body: &str) -> Result<WebApiResponse, TetherError>;
    fn post_json(&mut self, route: &str, json_body: &str) -> Result<WebApiResponse, TetherError>;
}

/// Core 3 `camctld` (`/tmp/server.sock`) IPC seam (`[BENCH-VERIFY]` wire opcodes on body).
pub trait CamctldClient: Send {
    /// Sends a bounded length-prefixed control frame and reads the reply payload.
    fn transact(&mut self, request: &[u8]) -> Result<Vec<u8>, TetherError>;
}

/// Clean-room local UNIX domain socket client for Core 3 `camctld` (`/tmp/server.sock`).
#[cfg(unix)]
pub struct UnixCamctldClient {
    stream: std::os::unix::net::UnixStream,
    max_reply_bytes: usize,
}

#[cfg(unix)]
impl UnixCamctldClient {
    pub const DEFAULT_MAX_REPLY_BYTES: usize = 1024 * 1024;

    pub fn connect(sock_path: &Path, timeout: Duration) -> Result<Self, TetherError> {
        assert_zero_flash_path(sock_path)?;
        let stream = std::os::unix::net::UnixStream::connect(sock_path).map_err(|e| {
            TetherError::Io(format!("camctld connect '{}': {e}", sock_path.display()))
        })?;
        stream
            .set_read_timeout(Some(timeout))
            .map_err(|e| TetherError::Io(format!("camctld set_read_timeout: {e}")))?;
        stream
            .set_write_timeout(Some(timeout))
            .map_err(|e| TetherError::Io(format!("camctld set_write_timeout: {e}")))?;
        Ok(Self {
            stream,
            max_reply_bytes: Self::DEFAULT_MAX_REPLY_BYTES,
        })
    }
}

#[cfg(unix)]
impl CamctldClient for UnixCamctldClient {
    fn transact(&mut self, request: &[u8]) -> Result<Vec<u8>, TetherError> {
        let len = u32::try_from(request.len())
            .map_err(|_| TetherError::InvalidArgument("camctld request > u32::MAX".to_string()))?;
        self.stream
            .write_all(&len.to_le_bytes())
            .and_then(|()| self.stream.write_all(request))
            .and_then(|()| self.stream.flush())
            .map_err(|e| TetherError::Io(format!("camctld write: {e}")))?;
        let mut hdr = [0u8; 4];
        self.stream
            .read_exact(&mut hdr)
            .map_err(|e| TetherError::Io(format!("camctld read len: {e}")))?;
        let reply_len = u32::from_le_bytes(hdr) as usize;
        if reply_len > self.max_reply_bytes {
            return Err(TetherError::Protocol(format!(
                "camctld reply {reply_len} B exceeds cap {} B",
                self.max_reply_bytes
            )));
        }
        let mut reply = vec![0u8; reply_len];
        self.stream
            .read_exact(&mut reply)
            .map_err(|e| TetherError::Io(format!("camctld read body: {e}")))?;
        Ok(reply)
    }
}

/// Typed `GET /v1/props` telemetry subset used by `af/hil` safety interlocks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WebApiProps {
    pub err_code: u16,
    pub model: String,
    pub firmware_version: String,
    pub serial_no: String,
    /// Battery state-of-charge (`0..=100 %`).
    pub battery: u8,
    /// Stock thermal warning boolean (`true` maps to cutout `450` = `45.0 °C`).
    pub hot: bool,
    /// Optional sensor/body temperature in `0.1 °C` when exposed by Core 3 daemon.
    #[serde(default)]
    pub temp_deci_c: Option<i16>,
    /// Current aperture f-number (e.g. `2.8`, `5.6`).
    #[serde(default)]
    pub av: Option<f64>,
    /// Optional focus step reported by Core 3 (`[BENCH-VERIFY]` via `camctld`).
    #[serde(default)]
    pub focus_step: Option<i32>,
}

/// Typed `POST /v1/lens/focus` (S1 half-press, `ReleaseOption` mode=0) outcome.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct S1FocusReceipt {
    pub err_code: u16,
    pub focused: bool,
    #[serde(default)]
    pub focus_step: Option<i32>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ShootResponse {
    err_code: u16,
    /// Relative DNG path under `/v1/photos/`, e.g. `"100RICOH/R0000001.DNG"`.
    captured_file: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct StatusResponse {
    err_code: u16,
}

/// Decoded Ricoh `0xC634` (`DNGPrivateData`) MakerNote entries for the binary-verified
/// GR IV `v1.21` active tag list (`0x000D`, `0x0047`, `0x005D`, `0x023C`, `0x040A` @ `0x53B7_5700`).
/// Internal struct offsets of `0x023C` (`UNDEF[2644]`) and `0x040A` (`UNDEF[1904]`) are
/// preserved as raw bytes until `[BENCH-VERIFY]`'d on live GR IV DNG captures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RicohMakerNoteAf {
    /// Verified `0x000D` (`SHORT[1]`) scalar entry, if present.
    pub tag_000d_u16: Option<u16>,
    /// Verified `0x0047` (`SBYTE[1]`) signed byte entry, if present.
    pub tag_0047_i8: Option<i8>,
    /// Verified `0x005D` (`UNDEF[4]`) 4-byte entry, if present.
    pub tag_005d: Option<[u8; 4]>,
    /// Verified `0x023C` (`UNDEF[2644]`) raw Hybrid-AF payload bytes, if present.
    pub hybrid_af_023c: Option<Vec<u8>>,
    /// Verified `0x040A` (`UNDEF[1904]`) raw Hybrid-AF payload bytes, if present.
    pub hybrid_af_040a: Option<Vec<u8>>,
    /// All decoded `(tag_id, scalar_or_blob_byte_len)` pairs in sub-IFD order.
    pub raw_tags: Vec<(u16, u32)>,
}

/// Tier-0 stock control seam extending [`TetherTransport`] with explicit S1 AF trigger
/// and optional `camctld` passthrough.
pub trait Tier0StockBridge: TetherTransport + Send {
    /// Triggers stock S1 half-press autofocus at normalized ROI `(roi_x, roi_y)` in `[0, 1]`.
    fn trigger_s1_focus(&mut self, roi_x: f64, roi_y: f64) -> Result<S1FocusReceipt, TetherError>;
    /// Queries stock `GET /v1/props` telemetry.
    fn query_props(&mut self) -> Result<WebApiProps, TetherError>;
}

/// Returns the exact restricted [`CapabilityFlags`] for `Tier0Stock` (stock GR IV `webapid`).
pub const fn gr4_tier0_capability_flags() -> CapabilityFlags {
    CapabilityFlags {
        af_trigger: true,
        live_view_stream: true,
        raw_still_capture: true,
        ram_hot_swap: false,
        on_silicon_bench: false,
        hardware_watchdog: false,
        exact_step_control: false,
        raw_phase_stream: false,
        af_trace_stream: false,
        ab_controller_switch: false,
        has_imu: true,
        has_ibis: true,
        interchangeable_lens: false,
    }
}

/// Clean-room Ricoh GR IV `v1.21` Tier-0 bridge implementing [`Tier0StockBridge`] and
/// [`TetherTransport`] over stock `webapid` + optional Core 3 `camctld` socket.
pub struct Gr4Tier0StockBridge<H: WebApiHttpClient> {
    http: H,
    camctld: Option<Box<dyn CamctldClient>>,
    caps: DeviceCaps,
    started_at: Instant,
    f_number: f64,
    last_focus_step: i32,
    frame_seq: u64,
    capture_seq: u64,
    shutter_actuations: u32,
}

impl<H: WebApiHttpClient> Gr4Tier0StockBridge<H> {
    pub fn new(http: H, camctld: Option<Box<dyn CamctldClient>>) -> Result<Self, TetherError> {
        let profile = CameraHilProfile::builtin("ricoh_gr4")?;
        let mut caps = profile.caps;
        caps.tier = TetherTier::Tier0Stock;
        caps.flags = gr4_tier0_capability_flags();
        let f_number = caps.lens.min_f_number;
        Ok(Self {
            http,
            camctld,
            caps,
            started_at: Instant::now(),
            f_number,
            last_focus_step: 0,
            frame_seq: 0,
            capture_seq: 0,
            shutter_actuations: 0,
        })
    }

    /// Sends a raw control transaction to `/tmp/server.sock` when a [`CamctldClient`] is attached.
    pub fn camctld_transact(&mut self, request: &[u8]) -> Result<Vec<u8>, TetherError> {
        let Some(client) = self.camctld.as_mut() else {
            return Err(TetherError::UnsupportedCapability {
                op: "camctld_unix_transact",
                required: TetherTier::Tier1RamAgent,
                actual: TetherTier::Tier0Stock,
            });
        };
        client.transact(request)
    }

    fn elapsed_ms(&self) -> u64 {
        self.started_at
            .elapsed()
            .as_millis()
            .min(u128::from(u64::MAX)) as u64
    }

    fn props_to_health(&mut self, p: &WebApiProps) -> DeviceHealth {
        if let Some(step) = p.focus_step {
            self.last_focus_step = step;
        }
        if let Some(av) = p.av {
            if av.is_finite()
                && av >= self.caps.lens.min_f_number
                && av <= self.caps.lens.max_f_number
            {
                self.f_number = av;
            }
        }
        // Fail closed on `hot: true` by reporting 45.0 °C (>= 42.0 °C cutout).
        let temp_deci_c = match (p.hot, p.temp_deci_c) {
            (true, Some(t)) => t.max(450),
            (true, None) => 450,
            (false, Some(t)) => t,
            // `[BENCH-VERIFY]` stock `/v1/props` exposes boolean `hot` without °C; 30.0 °C nominal.
            (false, None) => 300,
        };
        DeviceHealth {
            device_ts_ms: self.elapsed_ms(),
            temp_deci_c,
            battery_soc_pct: p.battery.min(100),
            position_steps: self.last_focus_step,
            cumulative_coil_ms: 0,
            shutter_actuations: self.shutter_actuations,
            flash_write_count: 0,
            active_slot: ControllerSlot::Stock,
            model_generation: 0,
            tune_generation: 0,
            watchdog_reverts: 0,
            attached_lens_id: self.caps.lens.lens_id.clone(),
            ibis_active: self.caps.flags.has_ibis,
        }
    }
}

impl<H: WebApiHttpClient> Tier0StockBridge for Gr4Tier0StockBridge<H> {
    fn trigger_s1_focus(&mut self, roi_x: f64, roi_y: f64) -> Result<S1FocusReceipt, TetherError> {
        if !roi_x.is_finite()
            || !roi_y.is_finite()
            || !(0.0..=1.0).contains(&roi_x)
            || !(0.0..=1.0).contains(&roi_y)
        {
            return Err(TetherError::InvalidArgument(
                "S1 focus ROI (roi_x, roi_y) must be finite in [0.0, 1.0]".to_string(),
            ));
        }
        let px = (roi_x * 100.0).round() as u32;
        let py = (roi_y * 100.0).round() as u32;
        // `POST /v1/lens/focus` maps to `ReleaseOption::Create(0, true, x, y, false)` with
        // default `pos=50,50` (@ `0x69192`); `[BENCH-VERIFY]` JSON vs form-urlencoded body.
        let body = format!("{{\"pos\":\"{px},{py}\"}}");
        let rsp = self.http.post_json(WEBAPI_FOCUS_ROUTE, &body)?;
        let bytes = rsp.ensure_ok(WEBAPI_FOCUS_ROUTE)?;
        let rcpt: S1FocusReceipt = serde_json::from_slice(bytes)
            .map_err(|e| TetherError::Protocol(format!("webapid S1 focus JSON: {e}")))?;
        if rcpt.err_code != 200 {
            return Err(TetherError::DeviceRejected {
                code: rcpt.err_code,
                message: format!("webapid S1 focus errCode={}", rcpt.err_code),
            });
        }
        if let Some(step) = rcpt.focus_step {
            self.last_focus_step = step;
        }
        Ok(rcpt)
    }

    fn query_props(&mut self) -> Result<WebApiProps, TetherError> {
        let rsp = self.http.get(WEBAPI_PROPS_ROUTE)?;
        let bytes = rsp.ensure_ok(WEBAPI_PROPS_ROUTE)?;
        let props: WebApiProps = serde_json::from_slice(bytes)
            .map_err(|e| TetherError::Protocol(format!("webapid /v1/props JSON: {e}")))?;
        if props.err_code != 200 {
            return Err(TetherError::DeviceRejected {
                code: props.err_code,
                message: format!("webapid /v1/props errCode={}", props.err_code),
            });
        }
        Ok(props)
    }
}

impl<H: WebApiHttpClient> TetherTransport for Gr4Tier0StockBridge<H> {
    fn probe(&mut self) -> Result<DeviceCaps, TetherError> {
        let props = self.query_props()?;
        self.caps.firmware_version = props.firmware_version.clone();
        self.caps.body_serial = props.serial_no.clone();
        let _ = self.props_to_health(&props);
        Ok(self.caps.clone())
    }

    fn health(&mut self) -> Result<DeviceHealth, TetherError> {
        let props = self.query_props()?;
        Ok(self.props_to_health(&props))
    }

    fn heartbeat(&mut self, _ttl_ms: u32) -> Result<DeviceHealth, TetherError> {
        self.health()
    }

    fn step_to(
        &mut self,
        _target_steps: i32,
        _max_velocity_sps: u32,
    ) -> Result<gr_af_hil::StepReceipt, TetherError> {
        Err(TetherError::UnsupportedCapability {
            op: "step_to",
            required: TetherTier::Tier2LiveLoop,
            actual: TetherTier::Tier0Stock,
        })
    }

    fn set_aperture(&mut self, f_number: f64) -> Result<f64, TetherError> {
        if !f_number.is_finite()
            || f_number < self.caps.lens.min_f_number
            || f_number > self.caps.lens.max_f_number
        {
            return Err(TetherError::InvalidArgument(format!(
                "aperture f/{f_number:.2} outside [{:.1}, {:.1}]",
                self.caps.lens.min_f_number, self.caps.lens.max_f_number
            )));
        }
        // `[BENCH-VERIFY]`: stock `PUT /v1/params/camera` `av` encoding (numeric vs string;
        // sent as JSON number matching `WebApiProps.av: Option<f64>`).
        let body = format!("{{\"av\":{f_number:.1}}}");
        let rsp = self.http.put_json(WEBAPI_PARAMS_ROUTE, &body)?;
        let bytes = rsp.ensure_ok(WEBAPI_PARAMS_ROUTE)?;
        let st: StatusResponse = serde_json::from_slice(bytes)
            .map_err(|e| TetherError::Protocol(format!("webapid PUT /v1/params/camera: {e}")))?;
        if st.err_code != 200 {
            return Err(TetherError::DeviceRejected {
                code: st.err_code,
                message: format!("webapid set_aperture errCode={}", st.err_code),
            });
        }
        self.f_number = f_number;
        Ok(self.f_number)
    }

    fn capture_snapshot(&mut self) -> Result<LiveSnapshot, TetherError> {
        let rsp = self.http.get(WEBAPI_LIVEVIEW_ROUTE)?;
        let stream = rsp.ensure_ok(WEBAPI_LIVEVIEW_ROUTE)?;
        let lv = decode_liveview_sharpness(
            stream,
            self.frame_seq + 1,
            self.elapsed_ms(),
            self.f_number,
        )?;
        self.frame_seq += 1;
        Ok(LiveSnapshot {
            commanded_pos_steps: self.last_focus_step,
            live_view: lv,
            phase: None,
            trace: None,
        })
    }

    fn capture_raw_still(&mut self) -> Result<RawStillAnchor, TetherError> {
        let shoot = self
            .http
            .post_json(WEBAPI_SHOOT_ROUTE, "{\"af\":\"off\",\"format\":\"dng\"}")?;
        let shoot_bytes = shoot.ensure_ok(WEBAPI_SHOOT_ROUTE)?;
        let sr: ShootResponse = serde_json::from_slice(shoot_bytes)
            .map_err(|e| TetherError::Protocol(format!("webapid shoot JSON: {e}")))?;
        if sr.err_code != 200 {
            return Err(TetherError::DeviceRejected {
                code: sr.err_code,
                message: format!("webapid shoot errCode={}", sr.err_code),
            });
        }
        // Account for the physical shutter actuation immediately after `err_code == 200`
        // (the leaf shutter already fired, even if subsequent download/parse fails).
        self.shutter_actuations = self.shutter_actuations.saturating_add(1);
        // Reject any path traversal, percent-encoding, query/fragment, backslash, or control char.
        if !is_safe_captured_file(&sr.captured_file) {
            return Err(TetherError::Protocol(format!(
                "unsafe webapid capturedFile '{}'",
                sr.captured_file
            )));
        }
        let photo_route = format!("{WEBAPI_PHOTOS_PREFIX}{}", sr.captured_file);
        let dng_rsp = self.http.get(&photo_route)?;
        let dng = dng_rsp.ensure_ok(&photo_route)?;
        let mn = parse_dng_ricoh_makernote(dng)?;
        let sha_hex = hex::encode(Sha256::digest(dng));
        self.capture_seq += 1;
        Ok(RawStillAnchor {
            capture_id: self.capture_seq,
            position_steps: self.last_focus_step,
            raw_mtf50_cpp: 0.0,
            f_number: self.f_number,
            // `[BENCH-VERIFY]`: populate from standard DNG EXIF ExposureTime/ISOSpeedRatings on body.
            exposure_us: 10_000,
            gain_iso: 100,
            cfa_kind: ColorFilterKind::Bayer2x2,
            is_native_raw: true,
            shutter_actuated: true,
            exif_af_tags: mn.raw_tags,
            raw_sha256: sha_hex,
        })
    }

    fn hot_swap(
        &mut self,
        _payload: &gr_af_hil::HotSwapPayload,
    ) -> Result<gr_af_hil::HotSwapReceipt, TetherError> {
        Err(TetherError::UnsupportedCapability {
            op: "hot_swap",
            required: TetherTier::Tier1RamAgent,
            actual: TetherTier::Tier0Stock,
        })
    }

    fn bench_model(
        &mut self,
        _req: &gr_af_hil::BenchRequest,
    ) -> Result<gr_af_hil::BenchReceipt, TetherError> {
        Err(TetherError::UnsupportedCapability {
            op: "bench_model",
            required: TetherTier::Tier1RamAgent,
            actual: TetherTier::Tier0Stock,
        })
    }

    fn set_controller_slot(
        &mut self,
        _slot: ControllerSlot,
    ) -> Result<ControllerSlot, TetherError> {
        Err(TetherError::UnsupportedCapability {
            op: "set_controller_slot",
            required: TetherTier::Tier2LiveLoop,
            actual: TetherTier::Tier0Stock,
        })
    }

    fn run_af_trial(
        &mut self,
        req: &gr_af_hil::TrialRequest,
    ) -> Result<gr_af_hil::TrialOutcome, TetherError> {
        let initial_pos = self.last_focus_step;
        let applied_f = self.set_aperture(req.f_number)?;
        let t0 = Instant::now();
        let s1 = self.trigger_s1_focus(req.roi_x_norm, req.roi_y_norm)?;
        let lock_latency_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        let snap = self.capture_snapshot()?;
        let (final_pos, lock_mtf, shutter_used) = if req.capture_raw_still {
            let raw = self.capture_raw_still()?;
            (
                raw.position_steps,
                raw.raw_mtf50_cpp.max(snap.live_view.mtf50_cpp),
                true,
            )
        } else {
            (self.last_focus_step, snap.live_view.mtf50_cpp, false)
        };
        Ok(gr_af_hil::TrialOutcome {
            slot: ControllerSlot::Stock,
            scene_index: req.scene_index,
            initial_pos_steps: initial_pos,
            final_pos_steps: final_pos,
            converged: s1.focused,
            lock_latency_ms,
            lock_mtf50_cpp: lock_mtf,
            reference_peak_mtf50_cpp: lock_mtf,
            move_count: u16::from(final_pos != initial_pos),
            reversal_count: 0,
            active_coil_ms: 0.0,
            energy_mj: 0.0,
            f_number: applied_f,
            ev: snap.live_view.ev,
            shutter_used,
            trace_crc32: None,
        })
    }

    fn revert_to_stock(&mut self) -> Result<DeviceHealth, TetherError> {
        self.health()
    }
}

fn is_safe_captured_file(rel: &str) -> bool {
    if rel.is_empty()
        || rel.starts_with('/')
        || rel.ends_with('/')
        || rel.contains("//")
        || rel.contains("..")
    {
        return false;
    }
    rel.bytes()
        .all(|b| b.is_ascii_graphic() && !matches!(b, b'%' | b'\\' | b'?' | b'#' | b':'))
        && rel
            .split('/')
            .all(|seg| !seg.is_empty() && seg != "." && seg != "..")
}

/// Extracts the first complete JPEG frame (`FFD8 .. FFD9`) from a multipart MJPEG stream by
/// stepping across length-prefixed JPEG segments (`APPn` incl. `APP15 "Y8\0\0"`, `APP1` EXIF
/// thumbnails, `DQT`, `DHT`, `SOF0`/`SOF2`, `COM`, `DRI`) up to `SOS` (`0xFFDA`) and then
/// scanning entropy-coded data to the frame's real `EOI` (`0xFFD9`) — so `0xFFD9` inside an
/// `APP1` thumbnail or `Y8\0\0` pixel pair `(255, 217)` never truncates the frame early.
pub fn extract_first_mjpeg_frame(stream: &[u8]) -> Result<&[u8], TetherError> {
    let Some(soi) = stream.windows(2).position(|w| w == [0xFF, 0xD8]) else {
        return Err(TetherError::Protocol(
            "MJPEG liveview missing SOI (0xFFD8)".to_string(),
        ));
    };
    let mut pos = soi + 2;
    while pos + 1 < stream.len() {
        if stream[pos] != 0xFF {
            return Err(TetherError::Protocol(
                "MJPEG frame expected 0xFF marker prefix".to_string(),
            ));
        }
        // Skip optional 0xFF fill bytes per ITU-T T.81 B.1.1.2.
        while pos < stream.len() && stream[pos] == 0xFF {
            pos += 1;
        }
        if pos >= stream.len() {
            break;
        }
        let marker = stream[pos];
        pos += 1;
        match marker {
            0xD9 => return Ok(&stream[soi..pos]),
            // Standalone markers without a 2-byte length (TEM 0x01, RST0..7, SOI).
            0x00 | 0x01 | 0xD0..=0xD8 => continue,
            // Start of Scan (SOS): skip SOS header, then scan entropy data to unstuffed EOI.
            0xDA => {
                let len_end = pos.checked_add(2).ok_or_else(|| {
                    TetherError::Protocol("MJPEG SOS length overflow".to_string())
                })?;
                let len_bytes = stream.get(pos..len_end).ok_or_else(|| {
                    TetherError::Protocol("MJPEG truncated SOS header".to_string())
                })?;
                let seg_len = u16::from_be_bytes([len_bytes[0], len_bytes[1]]) as usize;
                if seg_len < 2 {
                    return Err(TetherError::Protocol("MJPEG SOS seg_len < 2".to_string()));
                }
                pos = pos
                    .checked_add(seg_len)
                    .ok_or_else(|| TetherError::Protocol("MJPEG SOS span overflow".to_string()))?;
                while pos + 1 < stream.len() {
                    if stream[pos] == 0xFF {
                        let next = stream[pos + 1];
                        if next == 0xD9 {
                            return Ok(&stream[soi..pos + 2]);
                        }
                        if next == 0xFF {
                            pos += 1;
                            continue;
                        }
                        // Byte-stuffed 0xFF00 or restart marker 0xFFD0..=0xFFD7: advance 2.
                        pos += 2;
                        continue;
                    }
                    pos += 1;
                }
                break;
            }
            _ => {
                let len_end = pos.checked_add(2).ok_or_else(|| {
                    TetherError::Protocol("MJPEG segment length overflow".to_string())
                })?;
                let len_bytes = stream.get(pos..len_end).ok_or_else(|| {
                    TetherError::Protocol("MJPEG truncated segment length".to_string())
                })?;
                let seg_len = u16::from_be_bytes([len_bytes[0], len_bytes[1]]) as usize;
                if seg_len < 2 {
                    return Err(TetherError::Protocol(
                        "MJPEG segment length < 2".to_string(),
                    ));
                }
                let next_pos = pos.checked_add(seg_len).ok_or_else(|| {
                    TetherError::Protocol("MJPEG segment span overflow".to_string())
                })?;
                if next_pos > stream.len() {
                    return Err(TetherError::Protocol(
                        "MJPEG truncated segment payload".to_string(),
                    ));
                }
                pos = next_pos;
            }
        }
    }
    Err(TetherError::Protocol(
        "MJPEG liveview missing EOI (0xFFD9)".to_string(),
    ))
}

/// Computes normalized Sobel/Tenengrad sharpness and MTF50 proxy on an 8-bit luma plane.
pub fn compute_luma_obs(
    luma: &[u8],
    width: usize,
    height: usize,
    frame_id: u64,
    device_ts_ms: u64,
    f_number: f64,
) -> Result<LiveViewObs, TetherError> {
    let expected = width
        .checked_mul(height)
        .ok_or_else(|| TetherError::InvalidArgument("luma dimensions overflow".to_string()))?;
    if width < 4 || height < 4 || luma.len() != expected {
        return Err(TetherError::InvalidArgument(format!(
            "invalid luma plane {width}x{height} (len={})",
            luma.len()
        )));
    }
    let n = expected as f64;
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut sat = 0usize;
    for &y in luma {
        let yf = f64::from(y) / 255.0;
        sum += yf;
        sum_sq += yf * yf;
        if y >= 250 {
            sat += 1;
        }
    }
    let mean_luma = (sum / n).clamp(0.0, 1.0);
    let var = (sum_sq / n - mean_luma * mean_luma).max(0.0);
    let contrast = (2.0 * var.sqrt()).clamp(0.0, 1.0);

    let mut ten_sum = 0.0_f64;
    let mut ten_cnt = 0usize;
    for r in 1..(height - 1) {
        for c in 1..(width - 1) {
            let p = |rr: usize, cc: usize| f64::from(luma[rr * width + cc]) / 255.0;
            let gx = -p(r - 1, c - 1) + p(r - 1, c + 1) - 2.0 * p(r, c - 1) + 2.0 * p(r, c + 1)
                - p(r + 1, c - 1)
                + p(r + 1, c + 1);
            let gy = -p(r - 1, c - 1) - 2.0 * p(r - 1, c) - p(r - 1, c + 1)
                + p(r + 1, c - 1)
                + 2.0 * p(r + 1, c)
                + p(r + 1, c + 1);
            ten_sum += gx * gx + gy * gy;
            ten_cnt += 1;
        }
    }
    let tenengrad = if ten_cnt > 0 {
        ten_sum / (ten_cnt as f64)
    } else {
        0.0
    };
    let mtf50_cpp = (0.5 * (tenengrad.sqrt() / (contrast.max(0.05) * 4.0))).clamp(0.0, 0.5);
    let mut patch = Vec::with_capacity(64);
    let rows = height.min(8);
    let cols = width.min(8);
    for r in 0..rows {
        let sr = r * height / rows;
        for c in 0..cols {
            let sc = c * width / cols;
            patch.push(luma[sr * width + sc]);
        }
    }
    Ok(LiveViewObs {
        frame_id,
        device_ts_ms,
        width_px: width as u32,
        height_px: height as u32,
        mtf50_cpp,
        tenengrad,
        contrast,
        mean_luma,
        noise_sigma_adu: 1.5,
        saturated_frac: (sat as f64) / n,
        exposure_us: 16_667,
        gain_iso: 200,
        f_number,
        ev: 9.0,
        imu_gyro_rad_s: None,
        luma_patch: patch,
    })
}

fn decode_liveview_sharpness(
    stream: &[u8],
    frame_id: u64,
    device_ts_ms: u64,
    f_number: f64,
) -> Result<LiveViewObs, TetherError> {
    let jpeg = extract_first_mjpeg_frame(stream)?;
    // Walk JPEG markers inside SOI..EOI: support APP15 (`FFEF`) raw 8-bit luma ROI
    // (`b"Y8\0\0" + u16 BE w + u16 BE h + pixels`) or SOF0 (`FFC0`) scan entropy/gradient.
    let mut pos = 2usize;
    let mut sof_dims: Option<(usize, usize)> = None;
    while pos + 4 <= jpeg.len() && jpeg[pos] == 0xFF {
        let marker = jpeg[pos + 1];
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        if marker == 0xFF {
            pos += 1;
            continue;
        }
        let seg_len = u16::from_be_bytes([jpeg[pos + 2], jpeg[pos + 3]]) as usize;
        if seg_len < 2 || pos + 2 + seg_len > jpeg.len() {
            return Err(TetherError::Protocol(
                "malformed JPEG segment length".to_string(),
            ));
        }
        let seg = &jpeg[pos + 4..pos + 2 + seg_len];
        if marker == 0xEF && seg.len() >= 8 && &seg[0..4] == b"Y8\0\0" {
            let w = u16::from_be_bytes([seg[4], seg[5]]) as usize;
            let h = u16::from_be_bytes([seg[6], seg[7]]) as usize;
            return compute_luma_obs(&seg[8..], w, h, frame_id, device_ts_ms, f_number);
        }
        if (marker == 0xC0 || marker == 0xC2) && seg.len() >= 5 {
            let h = u16::from_be_bytes([seg[1], seg[2]]) as usize;
            let w = u16::from_be_bytes([seg[3], seg[4]]) as usize;
            sof_dims = Some((w, h));
        }
        pos += 2 + seg_len;
    }
    // `[BENCH-VERIFY]` When stock `webapid` returns a full baseline DCT JPEG without a
    // pre-decoded Y8 ROI segment, plug in the host JPEG luma decoder before computing MTF50.
    if let Some((w, h)) = sof_dims {
        return Err(TetherError::Protocol(format!(
            "baseline JPEG {w}x{h} requires host DCT luma decode ([BENCH-VERIFY])"
        )));
    }
    Err(TetherError::Protocol(
        "MJPEG frame missing SOF0/Y8 luma segment".to_string(),
    ))
}

/// Clean-room TIFF/DNG parser reading IFD0 tag `0xC634` (`DNGPrivateData`) and decoding
/// its `"RICOH\0"` (8-byte padded `"RICOH\0\0\0"`) MakerNote sub-IFD AF entries.
pub fn parse_dng_ricoh_makernote(dng: &[u8]) -> Result<RicohMakerNoteAf, TetherError> {
    if dng.len() < 16 {
        return Err(TetherError::Protocol("DNG header < 16 bytes".to_string()));
    }
    let le = match &dng[0..4] {
        [b'I', b'I', 0x2A, 0x00] => true,
        [b'M', b'M', 0x00, 0x2A] => false,
        _ => {
            return Err(TetherError::Protocol(
                "invalid TIFF/DNG byte-order/magic".to_string(),
            ));
        }
    };
    let rd_u16 = |buf: &[u8], off: usize| -> Result<u16, TetherError> {
        let end = off
            .checked_add(2)
            .ok_or_else(|| TetherError::Protocol("TIFF u16 offset overflow".to_string()))?;
        let s = buf
            .get(off..end)
            .ok_or_else(|| TetherError::Protocol("TIFF u16 out of bounds".to_string()))?;
        Ok(if le {
            u16::from_le_bytes([s[0], s[1]])
        } else {
            u16::from_be_bytes([s[0], s[1]])
        })
    };
    let rd_u32 = |buf: &[u8], off: usize| -> Result<u32, TetherError> {
        let end = off
            .checked_add(4)
            .ok_or_else(|| TetherError::Protocol("TIFF u32 offset overflow".to_string()))?;
        let s = buf
            .get(off..end)
            .ok_or_else(|| TetherError::Protocol("TIFF u32 out of bounds".to_string()))?;
        Ok(if le {
            u32::from_le_bytes([s[0], s[1], s[2], s[3]])
        } else {
            u32::from_be_bytes([s[0], s[1], s[2], s[3]])
        })
    };

    let ifd0_off = usize::try_from(rd_u32(dng, 4)?)
        .map_err(|_| TetherError::Protocol("TIFF IFD0 offset overflow".to_string()))?;
    let entry_count = rd_u16(dng, ifd0_off)? as usize;
    if entry_count > 512 {
        return Err(TetherError::Protocol(format!(
            "TIFF IFD0 entry count {entry_count} exceeds sanity bound 512"
        )));
    }
    let mut priv_slice: Option<&[u8]> = None;
    for i in 0..entry_count {
        let rel = i
            .checked_mul(12)
            .and_then(|k| k.checked_add(2))
            .ok_or_else(|| TetherError::Protocol("TIFF IFD0 offset overflow".to_string()))?;
        let e = ifd0_off
            .checked_add(rel)
            .ok_or_else(|| TetherError::Protocol("TIFF IFD0 offset overflow".to_string()))?;
        let e_ty = e
            .checked_add(2)
            .ok_or_else(|| TetherError::Protocol("TIFF IFD0 entry overflow".to_string()))?;
        let e_cnt = e
            .checked_add(4)
            .ok_or_else(|| TetherError::Protocol("TIFF IFD0 entry overflow".to_string()))?;
        let e_val = e
            .checked_add(8)
            .ok_or_else(|| TetherError::Protocol("TIFF IFD0 entry overflow".to_string()))?;
        let tag = rd_u16(dng, e)?;
        let ty = rd_u16(dng, e_ty)?;
        let count = usize::try_from(rd_u32(dng, e_cnt)?)
            .map_err(|_| TetherError::Protocol("DNG 0xC634 count overflow".to_string()))?;
        if tag == TIFF_TAG_DNG_PRIVATE_DATA {
            // BYTE (1) or UNDEFINED (7).
            if ty != 1 && ty != 7 {
                return Err(TetherError::Protocol(format!(
                    "DNG 0xC634 unexpected TIFF type {ty}"
                )));
            }
            if count < 10 {
                return Err(TetherError::Protocol(
                    "DNG 0xC634 payload < 10 bytes".to_string(),
                ));
            }
            let off = usize::try_from(rd_u32(dng, e_val)?)
                .map_err(|_| TetherError::Protocol("DNG 0xC634 offset overflow".to_string()))?;
            let end = off
                .checked_add(count)
                .ok_or_else(|| TetherError::Protocol("DNG 0xC634 span overflow".to_string()))?;
            let bytes = dng
                .get(off..end)
                .ok_or_else(|| TetherError::Protocol("DNG 0xC634 out of bounds".to_string()))?;
            priv_slice = Some(bytes);
            break;
        }
    }
    let mn = priv_slice.ok_or_else(|| {
        TetherError::Protocol("DNG missing IFD0 tag 0xC634 (DNGPrivateData)".to_string())
    })?;
    if !mn.starts_with(b"RICOH\0") || mn.len() < 10 {
        return Err(TetherError::Protocol(
            "DNG 0xC634 missing 'RICOH\\0' MakerNote signature".to_string(),
        ));
    }
    // 8-byte padded header (`"RICOH\0\0\0"`), followed by standard TIFF sub-IFD.
    // (`[BENCH-VERIFY]`: MakerNote-relative sub-IFD value offsets on live GR IV DNGs.)
    let sub_off = 8usize;
    let sub_count = rd_u16(mn, sub_off)? as usize;
    if sub_count > 256 {
        return Err(TetherError::Protocol(format!(
            "Ricoh 0xC634 sub-IFD count {sub_count} exceeds sanity bound 256"
        )));
    }
    let mut out = RicohMakerNoteAf {
        tag_000d_u16: None,
        tag_0047_i8: None,
        tag_005d: None,
        hybrid_af_023c: None,
        hybrid_af_040a: None,
        raw_tags: Vec::with_capacity(sub_count),
    };
    const MAX_MN_BLOB_BYTES: usize = 65_536;
    for i in 0..sub_count {
        let rel = i
            .checked_mul(12)
            .and_then(|k| k.checked_add(2))
            .ok_or_else(|| TetherError::Protocol("Ricoh 0xC634 offset overflow".to_string()))?;
        let e = sub_off
            .checked_add(rel)
            .ok_or_else(|| TetherError::Protocol("Ricoh 0xC634 offset overflow".to_string()))?;
        let e_val = e
            .checked_add(8)
            .ok_or_else(|| TetherError::Protocol("Ricoh 0xC634 entry overflow".to_string()))?;
        let tag = rd_u16(mn, e)?;
        let ty = rd_u16(
            mn,
            e.checked_add(2)
                .ok_or_else(|| TetherError::Protocol("Ricoh 0xC634 entry overflow".to_string()))?,
        )?;
        let count = rd_u32(
            mn,
            e.checked_add(4)
                .ok_or_else(|| TetherError::Protocol("Ricoh 0xC634 entry overflow".to_string()))?,
        )?;
        let raw_val = rd_u32(mn, e_val)?;
        // Inline `count == 1` scalar TIFF types only: 1=BYTE, 3=SHORT, 4=LONG, 6=SBYTE, 8=SSHORT, 9=SLONG
        // (excludes 5=RATIONAL / 10=SRATIONAL / 12=DOUBLE whose value word is an out-of-line offset).
        if count == 1 && matches!(ty, 1 | 3 | 4 | 6 | 8 | 9) {
            let val_end = e_val
                .checked_add(4)
                .ok_or_else(|| TetherError::Protocol("Ricoh 0xC634 value overflow".to_string()))?;
            let vb = mn.get(e_val..val_end).ok_or_else(|| {
                TetherError::Protocol("Ricoh 0xC634 value out of bounds".to_string())
            })?;
            let unsigned_val: u32 = match ty {
                1 => u32::from(vb[0]),
                6 => (vb[0] as i8 as i32) as u32,
                3 => u32::from(rd_u16(mn, e_val)?),
                8 => i32::from(rd_u16(mn, e_val)? as i16) as u32,
                _ => raw_val,
            };
            if tag == RICOH_MN_TAG_000D && ty == 3 {
                out.tag_000d_u16 = Some(rd_u16(mn, e_val)?);
            } else if tag == RICOH_MN_TAG_0047 && ty == 6 {
                out.tag_0047_i8 = Some(vb[0] as i8);
            }
            out.raw_tags.push((tag, unsigned_val));
        } else if tag == RICOH_MN_TAG_005D && (ty == 7 || ty == 1) && count == 4 {
            let val_end = e_val
                .checked_add(4)
                .ok_or_else(|| TetherError::Protocol("Ricoh 0x005D overflow".to_string()))?;
            let vb = mn
                .get(e_val..val_end)
                .ok_or_else(|| TetherError::Protocol("Ricoh 0x005D out of bounds".to_string()))?;
            out.tag_005d = Some([vb[0], vb[1], vb[2], vb[3]]);
            out.raw_tags.push((tag, count));
        } else if matches!(
            tag,
            RICOH_MN_TAG_HYBRID_AF_023C | RICOH_MN_TAG_HYBRID_AF_040A
        ) && (ty == 7 || ty == 1)
        {
            let blob_len = usize::try_from(count)
                .map_err(|_| TetherError::Protocol("Ricoh HybridAf count overflow".to_string()))?;
            if blob_len > MAX_MN_BLOB_BYTES {
                return Err(TetherError::Protocol(format!(
                    "Ricoh 0x{tag:04X} length {blob_len} exceeds cap {MAX_MN_BLOB_BYTES}"
                )));
            }
            let slice = if blob_len <= 4 {
                let end = e_val.checked_add(blob_len).ok_or_else(|| {
                    TetherError::Protocol("Ricoh HybridAf inline overflow".to_string())
                })?;
                mn.get(e_val..end)
            } else {
                let off = usize::try_from(raw_val).map_err(|_| {
                    TetherError::Protocol("Ricoh HybridAf offset overflow".to_string())
                })?;
                let end = off.checked_add(blob_len).ok_or_else(|| {
                    TetherError::Protocol("Ricoh HybridAf span overflow".to_string())
                })?;
                mn.get(off..end)
            }
            .ok_or_else(|| {
                TetherError::Protocol(format!("Ricoh 0x{tag:04X} payload out of bounds"))
            })?;
            if tag == RICOH_MN_TAG_HYBRID_AF_023C {
                out.hybrid_af_023c = Some(slice.to_vec());
            } else {
                out.hybrid_af_040a = Some(slice.to_vec());
            }
            out.raw_tags.push((tag, count));
        }
    }
    Ok(out)
}

/// Encodes a minimal clean-room little-endian DNG header carrying IFD0 `0xC634` (`"RICOH\0\0\0"`)
/// with the binary-verified active GR IV `v1.21` sub-IFD tags `0x000D` (`SHORT[1]`), `0x0047`
/// (`SBYTE[1]`), `0x005D` (`UNDEF[4]`), `0x023C` (`UNDEF[2644]`), and `0x040A` (`UNDEF[1904]`).
pub fn encode_minimal_ricoh_dng(
    tag_000d: u16,
    tag_0047: i8,
    hybrid_023c_seed: u8,
    hybrid_040a_seed: u8,
) -> Vec<u8> {
    const N_ENTRIES: usize = 5;
    let data_off_023c = 8 + 2 + N_ENTRIES * 12 + 4;
    let data_off_040a = data_off_023c + RICOH_MN_HYBRID_AF_023C_LEN;
    let entries: [(u16, u16, u32, [u8; 4]); N_ENTRIES] = [
        (RICOH_MN_TAG_000D, 3, 1, u32::from(tag_000d).to_le_bytes()),
        (RICOH_MN_TAG_0047, 6, 1, [tag_0047 as u8, 0, 0, 0]),
        (RICOH_MN_TAG_005D, 7, 4, [1, 21, 0, 0]),
        (
            RICOH_MN_TAG_HYBRID_AF_023C,
            7,
            RICOH_MN_HYBRID_AF_023C_LEN as u32,
            (data_off_023c as u32).to_le_bytes(),
        ),
        (
            RICOH_MN_TAG_HYBRID_AF_040A,
            7,
            RICOH_MN_HYBRID_AF_040A_LEN as u32,
            (data_off_040a as u32).to_le_bytes(),
        ),
    ];
    let total_mn = data_off_040a + RICOH_MN_HYBRID_AF_040A_LEN;
    let mut mn = Vec::with_capacity(total_mn);
    mn.extend_from_slice(b"RICOH\0\0\0");
    mn.extend_from_slice(&(N_ENTRIES as u16).to_le_bytes());
    for (tag, ty, cnt, val) in entries {
        mn.extend_from_slice(&tag.to_le_bytes());
        mn.extend_from_slice(&ty.to_le_bytes());
        mn.extend_from_slice(&cnt.to_le_bytes());
        mn.extend_from_slice(&val);
    }
    mn.extend_from_slice(&0u32.to_le_bytes());
    mn.resize(
        data_off_023c + RICOH_MN_HYBRID_AF_023C_LEN,
        hybrid_023c_seed,
    );
    mn.resize(total_mn, hybrid_040a_seed);

    // TIFF header (8 B) + IFD0 (2 + 12 + 4 = 18 B) => MakerNote starts at offset 26.
    let mn_off = 26u32;
    let mut dng = Vec::with_capacity(mn_off as usize + mn.len());
    dng.extend_from_slice(&[b'I', b'I', 0x2A, 0x00]);
    dng.extend_from_slice(&8u32.to_le_bytes());
    dng.extend_from_slice(&1u16.to_le_bytes());
    dng.extend_from_slice(&TIFF_TAG_DNG_PRIVATE_DATA.to_le_bytes());
    dng.extend_from_slice(&1u16.to_le_bytes()); // BYTE
    dng.extend_from_slice(&(mn.len() as u32).to_le_bytes());
    dng.extend_from_slice(&mn_off.to_le_bytes());
    dng.extend_from_slice(&0u32.to_le_bytes());
    dng.extend_from_slice(&mn);
    dng
}

/// Encodes a minimal clean-room MJPEG frame (`FFD8` + `APP15 "Y8\0\0"` luma ROI + `FFD9`).
/// Returns `Err(InvalidArgument)` if `luma.len() > 65_525` (`APP15` 16-bit segment cap) or
/// `luma.len() != usize::from(width) * usize::from(height)`.
pub fn encode_minimal_mjpeg_y8(
    width: u16,
    height: u16,
    luma: &[u8],
) -> Result<Vec<u8>, TetherError> {
    let expected = usize::from(width) * usize::from(height);
    if luma.len() != expected || luma.len() > 65_525 {
        return Err(TetherError::InvalidArgument(format!(
            "APP15 Y8 luma len {} invalid for {width}x{height} (max 65525)",
            luma.len()
        )));
    }
    let seg_len = (2 + 8 + luma.len()) as u16;
    let mut out = Vec::with_capacity(4 + usize::from(seg_len));
    out.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xEF]);
    out.extend_from_slice(&seg_len.to_be_bytes());
    out.extend_from_slice(b"Y8\0\0");
    out.extend_from_slice(&width.to_be_bytes());
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(luma);
    out.extend_from_slice(&[0xFF, 0xD9]);
    Ok(out)
}
