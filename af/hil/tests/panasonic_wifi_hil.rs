#![forbid(unsafe_code)]

//! End-to-end tests for Panasonic Lumix GM1/GM5 + `H-FS12032` 12-32 mm MFT
//! `CameraHilProfile` / `SafetyLimits`, the zero-flash `cam.cgi` codec, UDP
//! MJPEG frame-header parser, and `GuardedTransport<PanasonicWifiTransport<_>>`
//! against a deterministic in-memory fake responder (zero sockets, zero flash).

use std::sync::{Arc, Mutex};

use gr_af_hil::panasonic_wifi::{
    parse_capability_reply, parse_focus_step_reply, parse_lens_info_csv, parse_state_reply,
    parse_touch_trace_reply, parse_udp_mjpeg_frame, AfMode, CamCgiClient, CamCgiCommand,
    CamCgiResponse, DecodedLumaFrame, FocusMode, FocusStepCmd, LensRational, LiveViewSize,
    PanasonicGmBody, PanasonicWifiConfig, PanasonicWifiTransport, TouchPoint, TouchTracePhase,
    DEFAULT_STREAM_UDP_PORT, LENS_INFO_FIELD_COUNT, UDP_MJPEG_FIXED_HEADER_LEN,
};
use gr_af_hil::{
    h_fs12032_zone_for_focal_mm, ActuatorKind, BenchRequest, CameraHilProfile, ColorFilterKind,
    ControllerSlot, GuardedTransport, HotSwapPayload, HotSwapSlot, LinkKind, PhaseSensorKind,
    SafetyLimits, SafetyViolationKind, TetherError, TetherTier, TrialRequest, H_FS12032_MFD_TELE_M,
    H_FS12032_MFD_WIDE_M, H_FS12032_STROKE_MAX_STEPS, H_FS12032_STROKE_MIN_STEPS,
    H_FS12032_ZOOM_ZONES,
};

fn build_udp_mjpeg_datagram(tlv_len: u16, width: u16, height: u16, sof_marker: u8) -> Vec<u8> {
    let mut pkt = vec![0u8; UDP_MJPEG_FIXED_HEADER_LEN + usize::from(tlv_len)];
    pkt[0..4].copy_from_slice(&[0x01, 0x02, 0x03, 0x04]);
    pkt[30..32].copy_from_slice(&tlv_len.to_be_bytes());
    for (i, b) in pkt[UDP_MJPEG_FIXED_HEADER_LEN..].iter_mut().enumerate() {
        *b = (i & 0xff) as u8;
    }
    // Minimal valid SOI + SOF0/SOF2 (len=11, 8-bit, H, W, 1 component) + SOS + EOI.
    pkt.extend_from_slice(&[0xFF, 0xD8, 0xFF, sof_marker, 0x00, 0x0B, 0x08]);
    pkt.extend_from_slice(&height.to_be_bytes());
    pkt.extend_from_slice(&width.to_be_bytes());
    pkt.extend_from_slice(&[0x01, 0x01, 0x11, 0x00]);
    pkt.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x02, 0x55, 0xAA, 0xFF, 0xD9]);
    pkt
}

#[derive(Debug)]
struct FakeCameraState {
    body: PanasonicGmBody,
    now_ms: u64,
    rtt_ms: u64,
    focus_mode: String,
    focus_pos: i32,
    max_pos: i32,
    peak_pos: i32,
    normal_quantum: i32,
    fast_quantum: i32,
    focal_mm: i32,
    range_min_mm: i32,
    range_max_mm: i32,
    open_av_256: i32,
    batt_bars: u8,
    batt_max: u8,
    streaming_port: Option<u16>,
    lv_size: (u16, u16),
    captures: u32,
    log: Vec<String>,
}

impl FakeCameraState {
    fn new(body: PanasonicGmBody, initial_pos: i32, max_pos: i32) -> Self {
        Self {
            body,
            now_ms: 1_000,
            rtt_ms: 12,
            focus_mode: "afs".to_string(),
            focus_pos: initial_pos,
            max_pos,
            peak_pos: 500,
            normal_quantum: 3,
            fast_quantum: 20,
            focal_mm: 12,
            range_min_mm: 12,
            range_max_mm: 32,
            open_av_256: 925, // 2^(925/512) = f/3.50
            batt_bars: 3,
            batt_max: 3,
            streaming_port: None,
            lv_size: (320, 240),
            captures: 0,
            log: Vec::new(),
        }
    }

    fn lens_csv(&self) -> String {
        format!(
            "ok,{}/256,2304/256,{}/256,2304/256,{},mf_enable,{},{},pz_disable,100/10,ois_on",
            self.open_av_256, self.open_av_256, self.focal_mm, self.range_min_mm, self.range_max_mm
        )
    }
}

#[derive(Clone)]
struct FakePanasonicClient {
    state: Arc<Mutex<FakeCameraState>>,
}

fn xml_ok(inner: &str) -> CamCgiResponse {
    CamCgiResponse {
        status: 200,
        body: format!("<camrply><result>{inner}</result></camrply>"),
    }
}

impl CamCgiClient for FakePanasonicClient {
    fn get_cam_cgi(&mut self, query: &str) -> Result<CamCgiResponse, TetherError> {
        let mut s = self.state.lock().unwrap();
        s.now_ms += s.rtt_ms;
        s.log.push(query.to_string());

        if query == "mode=camcmd&value=recmode" || query == "mode=camcmd&value=touch_af_cancel" {
            return Ok(xml_ok("ok"));
        }
        if query == "mode=getinfo&type=capability" {
            let extra = match s.body {
                PanasonicGmBody::Gm1 => "",
                PanasonicGmBody::Gm5 => "<camspec>oneshot_af_enable</camspec>",
            };
            return Ok(CamCgiResponse {
                status: 200,
                body: format!(
                    "<camrply><result>ok</result><comm_proto_ver>{}</comm_proto_ver>{extra}</camrply>",
                    s.body.expected_comm_proto_ver()
                ),
            });
        }
        if query == "mode=getinfo&type=lens" {
            return Ok(xml_ok(&s.lens_csv()));
        }
        if query == "mode=getstate" {
            return Ok(CamCgiResponse {
                status: 200,
                body: format!(
                    "<camrply><result>ok</result><state><batt>{}/{}</batt><cammode>rec</cammode><remaincapacity>420</remaincapacity><sdwriteprotect>disable</sdwriteprotect></state></camrply>",
                    s.batt_bars, s.batt_max
                ),
            });
        }
        if let Some(mode) = query.strip_prefix("mode=setsetting&type=focusmode&value=") {
            s.focus_mode = mode.to_string();
            return Ok(xml_ok("ok"));
        }
        if let Some(sz) = query.strip_prefix("mode=setsetting&type=liveviewsize&value=") {
            s.lv_size = if sz == "vga" { (640, 480) } else { (320, 240) };
            return Ok(xml_ok("ok"));
        }
        if query.starts_with("mode=setsetting&type=focal&value=")
            || query.starts_with("mode=setsetting&type=afmode&value=")
        {
            return Ok(xml_ok("ok"));
        }
        if let Some(step) = query.strip_prefix("mode=camctrl&type=focus&value=") {
            if s.focus_mode != "mf" {
                return Ok(xml_ok("err_reject"));
            }
            let delta = match step {
                "tele-normal" => -s.normal_quantum,
                "tele-fast" => -s.fast_quantum,
                "wide-normal" => s.normal_quantum,
                "wide-fast" => s.fast_quantum,
                _ => return Ok(xml_ok("err_param")),
            };
            s.focus_pos = (s.focus_pos + delta).clamp(0, s.max_pos);
            return Ok(xml_ok(&format!("ok,{},{}", s.focus_pos, s.max_pos)));
        }
        if query.starts_with("mode=camctrl&type=touchaf&value=") {
            return Ok(xml_ok("ok"));
        }
        if let Some(rest) = query.strip_prefix("mode=camctrl&type=touch_trace&value=") {
            let (_, xy) = rest.split_once("&value2=").expect("value2");
            let (x, y) = xy.split_once('/').expect("x/y");
            return Ok(xml_ok(&format!("ok,{x},{y}")));
        }
        if query == "mode=camcmd&value=oneshot_af" {
            s.now_ms += 65;
            s.focus_pos = s.peak_pos;
            return Ok(xml_ok("ok"));
        }
        if let Some(port_s) = query.strip_prefix("mode=startstream&value=") {
            let port: u16 = port_s.parse().expect("port");
            s.streaming_port = Some(port);
            return Ok(xml_ok("ok"));
        }
        if query == "mode=stopstream" {
            s.streaming_port = None;
            return Ok(xml_ok("ok"));
        }
        if query == "mode=camcmd&value=capture" {
            s.captures += 1;
            return Ok(xml_ok("ok"));
        }
        Ok(CamCgiResponse {
            status: 400,
            body: "<camrply><result>err_param</result></camrply>".to_string(),
        })
    }

    fn recv_liveview_datagram(&mut self, udp_port: u16) -> Result<Vec<u8>, TetherError> {
        let mut s = self.state.lock().unwrap();
        if s.streaming_port != Some(udp_port) {
            return Err(TetherError::Io(format!(
                "stream not active on port {udp_port}"
            )));
        }
        s.now_ms += 33;
        Ok(build_udp_mjpeg_datagram(
            128,
            s.lv_size.0,
            s.lv_size.1,
            0xC0,
        ))
    }

    fn now_ms(&self) -> u64 {
        self.state.lock().unwrap().now_ms
    }

    fn decode_jpeg_luma(&self, _jpeg: &[u8]) -> Result<Option<DecodedLumaFrame>, TetherError> {
        let s = self.state.lock().unwrap();
        let err = f64::from((s.focus_pos - s.peak_pos).abs());
        let amp = (100.0 / (1.0 + (err / 40.0).powi(2))).round() as i32;
        let (w, h) = (16u32, 16u32);
        let mut luma = Vec::with_capacity(256);
        for y in 0..h {
            for x in 0..w {
                let sign = if ((x / 2) + (y / 2)) % 2 == 0 { 1 } else { -1 };
                luma.push((128 + sign * amp).clamp(0, 255) as u8);
            }
        }
        Ok(Some(DecodedLumaFrame {
            width_px: w,
            height_px: h,
            luma,
        }))
    }
}

#[test]
fn gm1_gm5_profiles_and_h_fs12032_zoom_table_match_verified_specs() {
    assert_eq!(SafetyLimits::BUILTIN_PROFILES.len(), 9);
    assert_eq!(H_FS12032_ZOOM_ZONES.len(), 32);
    assert_eq!(H_FS12032_ZOOM_ZONES[0].focus_stroke_steps, 1_570);
    assert_eq!(H_FS12032_ZOOM_ZONES[0].open_f_number, 3.50);
    assert_eq!(H_FS12032_ZOOM_ZONES[0].t_stop, 3.60);
    assert_eq!(H_FS12032_ZOOM_ZONES[17].focus_stroke_steps, 2_704);
    assert_eq!(H_FS12032_ZOOM_ZONES[18].focus_stroke_steps, 2_707);
    assert_eq!(H_FS12032_ZOOM_ZONES[21].focus_stroke_steps, 2_431);
    assert_eq!(H_FS12032_ZOOM_ZONES[31].focus_stroke_steps, 3_797);
    assert_eq!(H_FS12032_ZOOM_ZONES[31].open_f_number, 5.60);
    assert_eq!(H_FS12032_ZOOM_ZONES[31].t_stop, 5.80);

    for zone in &H_FS12032_ZOOM_ZONES[..18] {
        assert_eq!(zone.min_focus_distance_m, H_FS12032_MFD_WIDE_M);
    }
    for zone in &H_FS12032_ZOOM_ZONES[18..] {
        assert_eq!(zone.min_focus_distance_m, H_FS12032_MFD_TELE_M);
    }
    for fl in 12u16..=32 {
        let z = h_fs12032_zone_for_focal_mm(fl).expect("zone in 12..=32");
        let expected_mfd = if fl <= 20 { 0.20 } else { 0.30 };
        assert_eq!(z.min_focus_distance_m, expected_mfd, "fl={fl}");
    }
    assert_eq!(h_fs12032_zone_for_focal_mm(11), None);
    assert_eq!(h_fs12032_zone_for_focal_mm(33), None);

    for id in ["panasonic_gm1_12_32", "panasonic_gm5_12_32"] {
        let prof = CameraHilProfile::builtin(id).expect("profile");
        assert_eq!(prof.caps.tier, TetherTier::Tier0Stock);
        assert_eq!(prof.caps.flags.effective_tier(), TetherTier::Tier0Stock);
        assert_eq!(prof.caps.link, LinkKind::WifiStream);
        assert_eq!(prof.caps.phase_kind, PhaseSensorKind::None);
        assert_eq!(prof.caps.cfa_kind, ColorFilterKind::Bayer2x2);
        assert_eq!(
            (prof.caps.active_width_px, prof.caps.active_height_px),
            (4592, 3448)
        );
        assert_eq!((prof.caps.lv_width_px, prof.caps.lv_height_px), (640, 480));
        assert!(!prof.caps.flags.has_ibis);
        assert!(prof.caps.flags.interchangeable_lens);
        assert!(prof.caps.flags.exact_step_control);
        assert!(!prof.caps.flags.ram_hot_swap);
        assert!(!prof.caps.flags.on_silicon_bench);
        assert!(!prof.caps.flags.ab_controller_switch);
        assert_eq!(prof.caps.lens.actuator, ActuatorKind::Stepper);
        assert!(prof.caps.lens.has_ois);
        assert_eq!(prof.safety.pos_min_steps, 0);
        assert_eq!(prof.safety.pos_max_steps, H_FS12032_STROKE_MIN_STEPS);
        assert!(!prof.safety.allow_flash_writes);
        assert_eq!(prof.safety.max_shutter_actuations, 0);

        let toml = prof.safety.to_toml_string();
        assert!(toml.contains("min_focus_distance_m = 0.2000"));
        assert!(toml.contains("min_focus_distance_m = 0.3000"));
        assert_eq!(SafetyLimits::from_toml_str(&toml).unwrap(), prof.safety);
        assert!(SafetyLimits::from_toml_str(&toml.replace(
            "min_focus_distance_m = 0.2000",
            "min_focus_distance_m = 0.0"
        ))
        .is_err());

        let tele = prof.with_lens("panasonic_h_fs12032_32mm").unwrap();
        assert_eq!(tele.safety.pos_max_steps, H_FS12032_STROKE_MAX_STEPS);
        assert_eq!(tele.caps.lens.min_f_number, 5.60);
        assert_eq!(tele.caps.lens.max_f_number, 22.0);
        assert!(tele.with_lens("unregistered_mft_lens").is_err());
    }
}

#[test]
fn cam_cgi_codec_lens_csv_and_udp_mjpeg_parser_validate_strictly() {
    let pt = TouchPoint::new(500, 250).unwrap();
    assert_eq!(TouchPoint::from_norm(0.5, 0.25).unwrap(), pt);
    assert!(TouchPoint::new(1001, 0).is_err());
    assert!(TouchPoint::from_norm(f64::NAN, 0.5).is_err());
    assert!(TouchPoint::from_norm(-0.01, 0.5).is_err());

    assert_eq!(
        CamCgiCommand::FocusStep(FocusStepCmd::TeleNormal)
            .to_request_path()
            .unwrap(),
        "/cam.cgi?mode=camctrl&type=focus&value=tele-normal"
    );
    assert_eq!(
        CamCgiCommand::FocusStep(FocusStepCmd::WideFast)
            .to_query()
            .unwrap(),
        "mode=camctrl&type=focus&value=wide-fast"
    );
    assert_eq!(
        CamCgiCommand::OneShotAf.to_query().unwrap(),
        "mode=camcmd&value=oneshot_af"
    );
    assert_eq!(
        CamCgiCommand::TouchAf(pt).to_query().unwrap(),
        "mode=camctrl&type=touchaf&value=500/250"
    );
    assert_eq!(
        CamCgiCommand::TouchTrace {
            phase: TouchTracePhase::Continue,
            point: pt,
        }
        .to_query()
        .unwrap(),
        "mode=camctrl&type=touch_trace&value=continue&value2=500/250"
    );
    assert_eq!(
        CamCgiCommand::SetFocusMode(FocusMode::Mf)
            .to_query()
            .unwrap(),
        "mode=setsetting&type=focusmode&value=mf"
    );
    assert_eq!(
        CamCgiCommand::SetAfMode(AfMode::Pinpoint)
            .to_query()
            .unwrap(),
        "mode=setsetting&type=afmode&value=pinpoint"
    );
    assert_eq!(
        CamCgiCommand::SetLiveViewSize(LiveViewSize::Vga)
            .to_query()
            .unwrap(),
        "mode=setsetting&type=liveviewsize&value=vga"
    );
    assert_eq!(
        CamCgiCommand::StartStream {
            udp_port: DEFAULT_STREAM_UDP_PORT
        }
        .to_query()
        .unwrap(),
        "mode=startstream&value=49199"
    );
    assert!(CamCgiCommand::StartStream { udp_port: 8080 }
        .to_query()
        .is_err());

    // Focus step replies.
    let fs = parse_focus_step_reply("<camrply><result>ok,512,1024</result></camrply>").unwrap();
    assert_eq!((fs.cur_pos, fs.max_pos), (512, 1024));
    assert_eq!(parse_focus_step_reply("ok,0,1570").unwrap().cur_pos, 0);
    for bad in [
        "",
        "<camrply><result>ok,1,2</result>",
        "<camrply></camrply>",
        "err_busy",
        "ok,-1,1024",
        "ok,1025,1024",
        "ok,0,0",
        "ok,10",
        "ok,10,20,30",
        "ok,abc,100",
    ] {
        assert!(parse_focus_step_reply(bad).is_err(), "bad={bad}");
    }

    // Touch trace replies.
    let tt = parse_touch_trace_reply("<camrply><result>ok,640,320</result></camrply>").unwrap();
    assert_eq!((tt.x, tt.y), (640, 320));
    assert!(parse_touch_trace_reply("ok,1001,10").is_err());
    assert!(parse_touch_trace_reply("ok,-5,10").is_err());
    assert!(parse_touch_trace_reply("err_param").is_err());

    // 12-field lens CSV (16 printf specifiers).
    let csv = "ok,925/256,2304/256,1273/256,2304/256,12,mf_enable,12,32,pz_disable,100/10,ois_on";
    assert_eq!(csv.split(',').count(), LENS_INFO_FIELD_COUNT);
    let info = parse_lens_info_csv(&format!("<camrply><result>{csv}</result></camrply>")).unwrap();
    assert_eq!(info.to_csv(), csv);
    assert_eq!(info.rationals[0], LensRational { num: 925, den: 256 });
    assert!((info.rationals[0].apex_av_to_f_number() - 3.50).abs() < 0.01);
    assert!((info.rationals[2].apex_av_to_f_number() - 5.60).abs() < 0.01);
    assert!((info.rationals[1].apex_av_to_f_number() - 22.63).abs() < 0.01);
    assert_eq!(
        (info.focal_code, info.range_min, info.range_max),
        (12, 12, 32)
    );
    assert!(parse_lens_info_csv("ok,1/2,1/2,1/2,1/2,12,a,12,32,b,1/2").is_err()); // 11 fields
    assert!(parse_lens_info_csv(&format!("{csv},extra")).is_err()); // 13 fields
    assert!(parse_lens_info_csv(&csv.replace("100/10", "100/0")).is_err()); // div by zero
    assert!(parse_lens_info_csv(&csv.replace("925/256", "925")).is_err()); // missing slash
    assert!(parse_lens_info_csv("err_no_lens").is_err());

    // getstate conservative battery mapping & capability XML.
    for (batt, expected_soc) in [
        ("0/3", 0),
        ("1/3", 1),
        ("2/3", 33),
        ("3/3", 66),
        ("4/5", 60),
    ] {
        let xml = format!("<camrply><result>ok</result><batt>{batt}</batt></camrply>");
        assert_eq!(
            parse_state_reply(&xml).unwrap().battery_soc_pct,
            expected_soc
        );
    }
    assert!(parse_state_reply("<camrply><result>ok</result><batt>4/3</batt></camrply>").is_err());
    assert!(parse_state_reply("<camrply><result>ok</result><batt>0/0</batt></camrply>").is_err());
    assert!(parse_state_reply("<camrply><result>ok</result></camrply>").is_err());

    let cap = parse_capability_reply(
        "<camrply><result>ok</result><comm_proto_ver>1.4</comm_proto_ver><camspec>oneshot_af_enable</camspec></camrply>",
    )
    .unwrap();
    assert_eq!(cap.comm_proto_ver.as_deref(), Some("1.4"));
    assert!(cap.oneshot_af_advertised);

    // UDP MJPEG frame-header parser.
    for (tlv_len, w, h, marker) in [
        (0u16, 640u16, 480u16, 0xC0),
        (128, 640, 480, 0xC0),
        (292, 320, 240, 0xC2),
    ] {
        let pkt = build_udp_mjpeg_datagram(tlv_len, w, h, marker);
        let f = parse_udp_mjpeg_frame(&pkt).unwrap();
        assert_eq!(f.tlv_metadata.len(), usize::from(tlv_len));
        assert_eq!(f.jpeg_offset, 32 + usize::from(tlv_len));
        assert_eq!(f.dimensions, Some((w, h)));
        assert!(f.jpeg.starts_with(&[0xFF, 0xD8]) && f.jpeg.ends_with(&[0xFF, 0xD9]));
    }
    assert!(parse_udp_mjpeg_frame(&[0u8; 31]).is_err());
    let pkt = build_udp_mjpeg_datagram(64, 640, 480, 0xC0);
    assert!(parse_udp_mjpeg_frame(&pkt[..80]).is_err());
    let mut bad_soi = pkt.clone();
    bad_soi[32 + 64 + 1] = 0x00;
    assert!(parse_udp_mjpeg_frame(&bad_soi).is_err());
    let mut bad_eoi = pkt.clone();
    *bad_eoi.last_mut().unwrap() = 0x00;
    assert!(parse_udp_mjpeg_frame(&bad_eoi).is_err());

    // Config rejects fast initial sync step.
    let bad_cfg = PanasonicWifiConfig {
        sync_step: FocusStepCmd::WideFast,
        ..PanasonicWifiConfig::default()
    };
    assert!(bad_cfg.validate().is_err());
}

#[test]
fn guarded_panasonic_wifi_e2e_gm1_and_gm5_with_h_fs12032() {
    // Direct touch_trace & cancel check before wrapping.
    {
        let shared = Arc::new(Mutex::new(FakeCameraState::new(
            PanasonicGmBody::Gm1,
            200,
            1024,
        )));
        let mut t = PanasonicWifiTransport::new(
            PanasonicGmBody::Gm1,
            FakePanasonicClient { state: shared },
            PanasonicWifiConfig::default(),
        )
        .unwrap();
        assert!(!t.is_position_synced());
        let r1 = t
            .touch_trace(TouchTracePhase::Start, TouchPoint::new(100, 200).unwrap())
            .unwrap();
        assert_eq!((r1.x, r1.y), (100, 200));
        let r2 = t
            .touch_trace(TouchTracePhase::Stop, TouchPoint::new(300, 400).unwrap())
            .unwrap();
        assert_eq!((r2.x, r2.y), (300, 400));
        t.touch_af_cancel().unwrap();
    }

    for body in [PanasonicGmBody::Gm1, PanasonicGmBody::Gm5] {
        let shared = Arc::new(Mutex::new(FakeCameraState::new(body, 400, 1_570)));
        let client = FakePanasonicClient {
            state: Arc::clone(&shared),
        };
        let transport =
            PanasonicWifiTransport::new(body, client, PanasonicWifiConfig::default()).unwrap();
        let limits = SafetyLimits::for_profile(body.profile_id()).unwrap();

        // Zero-flash invariant rejects allow_flash_writes=true immediately.
        let mut unsafe_limits = limits.clone();
        unsafe_limits.allow_flash_writes = true;
        assert!(matches!(
            unsafe_limits.validate(),
            Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::FlashWriteForbidden,
                ..
            })
        ));

        let mut guarded = GuardedTransport::connect(transport, limits).expect("connect");
        assert_eq!(guarded.caps().tier, TetherTier::Tier0Stock);
        assert_eq!(guarded.limits().pos_max_steps, 1_570);

        // Initial 1-step MF sync executed exactly one wide-normal step: 400 -> 403.
        {
            let s = shared.lock().unwrap();
            let focus_cmds: Vec<&String> = s
                .log
                .iter()
                .filter(|q| q.starts_with("mode=camctrl&type=focus&"))
                .collect();
            assert_eq!(
                focus_cmds,
                vec!["mode=camctrl&type=focus&value=wide-normal"]
            );
            assert_eq!(s.focus_pos, 403);
            assert_eq!(s.lv_size, (640, 480));
        }

        // Defocused snapshot starts UDP stream once on 49199 and parses 640x480 SOF0.
        let snap_far = guarded.capture_snapshot().expect("snap far");
        assert_eq!(
            (snap_far.live_view.width_px, snap_far.live_view.height_px),
            (640, 480)
        );
        assert!(snap_far.phase.is_none());
        assert_eq!(snap_far.commanded_pos_steps, 403);

        // Closed-loop step_to toward MFD (403 -> 500, non-multiple of quantum 3) uses fast+normal.
        let rcpt = guarded.step_to(500, 2_400).expect("step to 500");
        assert_eq!(rcpt.start_pos_steps, 403);
        assert!(
            (rcpt.final_pos_steps - 500).abs() <= 3,
            "got {}",
            rcpt.final_pos_steps
        );
        assert_eq!(rcpt.direction, 1);
        {
            let s = shared.lock().unwrap();
            assert!(s.log.iter().any(|q| q.ends_with("value=wide-fast")));
            assert!(s.log.iter().any(|q| q.ends_with("value=wide-normal")));
        }

        let snap_near = guarded.capture_snapshot().expect("snap near");
        assert!(
            snap_near.live_view.tenengrad > snap_far.live_view.tenengrad,
            "near={} far={}",
            snap_near.live_view.tenengrad,
            snap_far.live_view.tenengrad
        );

        // Reverse toward infinity using tele-fast + tele-normal.
        shared.lock().unwrap().now_ms += 50;
        let rcpt_back = guarded.step_to(420, 2_400).expect("step to 420");
        assert!((rcpt_back.final_pos_steps - 420).abs() <= 3);
        assert_eq!(rcpt_back.direction, -1);
        assert!(rcpt_back.reversed);
        assert!(shared
            .lock()
            .unwrap()
            .log
            .iter()
            .any(|q| q.ends_with("value=tele-fast")));

        // Safety interlocks: soft stop, step delta, aperture, shutter budget, Tier 1/2 ops.
        assert!(matches!(
            guarded.step_to(1_571, 2_400),
            Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::SoftStopOutOfRange,
                ..
            })
        ));
        assert!(matches!(
            guarded.step_to(1_200, 2_400),
            Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::StepDeltaExceeded,
                ..
            })
        ));
        assert!(guarded.set_aperture(2.8).is_err());
        assert_eq!(guarded.set_aperture(5.6).unwrap(), 5.6);
        assert!(matches!(
            guarded.capture_raw_still(),
            Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::ShutterBudgetExceeded,
                ..
            })
        ));
        assert!(matches!(
            guarded.hot_swap(&HotSwapPayload::new(HotSwapSlot::Tune, "t", vec![1])),
            Err(TetherError::UnsupportedCapability { .. })
        ));
        assert!(matches!(
            guarded.bench_model(&BenchRequest {
                warmup_iters: 1,
                measure_iters: 2,
                input_seed: 0,
            }),
            Err(TetherError::UnsupportedCapability { .. })
        ));
        assert!(matches!(
            guarded.set_controller_slot(ControllerSlot::Candidate),
            Err(TetherError::UnsupportedCapability { .. })
        ));

        // Stock AF trial (touchaf + oneshot_af), 0 shutter wear, then re-sync on next step_to.
        let outcome = guarded
            .run_af_trial(&TrialRequest {
                scene_index: 0,
                initial_pos_steps: 420,
                roi_x_norm: 0.5,
                roi_y_norm: 0.5,
                f_number: 5.6,
                capture_raw_still: false,
                trial_seed: 1,
            })
            .expect("af trial");
        assert_eq!(outcome.slot, ControllerSlot::Stock);
        assert!(outcome.converged);
        assert!(!outcome.shutter_used);
        assert_eq!(shared.lock().unwrap().captures, 0);

        shared.lock().unwrap().now_ms += 50;
        let post_af = guarded.step_to(503, 2_400).expect("resync step");
        assert_eq!(post_af.start_pos_steps, 503); // oneshot_af moved to 500; 1-step sync -> 503
        assert_eq!(post_af.final_pos_steps, 503);

        // Mid-session zoom 12 mm -> 32 mm triggers LensChanged + auto-revert, then re-scope.
        let gen_before = guarded.calibration_generation();
        {
            let mut s = shared.lock().unwrap();
            s.focal_mm = 32;
            s.max_pos = H_FS12032_STROKE_MAX_STEPS;
            s.open_av_256 = 1273; // f/5.60
        }
        assert!(matches!(
            guarded.health(),
            Err(TetherError::LensChanged { .. })
        ));
        {
            let s = shared.lock().unwrap();
            assert_eq!(s.streaming_port, None);
            assert_eq!(s.focus_mode, "afs");
        }
        let new_caps = guarded.acknowledge_lens_swap().expect("ack 32mm");
        assert_eq!(new_caps.lens.lens_id, "panasonic_h_fs12032_32mm");
        assert_eq!(new_caps.lens.min_f_number, 5.60);
        assert_eq!(guarded.limits().pos_max_steps, H_FS12032_STROKE_MAX_STEPS);
        assert!(guarded.calibration_generation() > gen_before);

        // Battery drop to 1/3 bar (1% < 25% floor) aborts & reverts to stock.
        shared.lock().unwrap().batt_bars = 1;
        assert!(matches!(
            guarded.health(),
            Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::BatteryTooLow,
                ..
            })
        ));
        assert_eq!(shared.lock().unwrap().focus_mode, "afs");
        assert_eq!(guarded.audit().flash_writes_observed, 0);
        assert_eq!(guarded.audit().shutter_actuations, 0);
    }

    // Device max_pos < profile stroke (e.g. 1024) tightens GuardedTransport soft stop,
    // and explicit shutter budget = 1 allows exactly one capture.
    let shared = Arc::new(Mutex::new(FakeCameraState::new(
        PanasonicGmBody::Gm5,
        100,
        1_024,
    )));
    let transport = PanasonicWifiTransport::new(
        PanasonicGmBody::Gm5,
        FakePanasonicClient {
            state: Arc::clone(&shared),
        },
        PanasonicWifiConfig::default(),
    )
    .unwrap();
    let mut limits = SafetyLimits::for_profile("panasonic_gm5_12_32").unwrap();
    limits.max_shutter_actuations = 1;
    let mut guarded = GuardedTransport::connect(transport, limits).unwrap();
    assert_eq!(guarded.limits().pos_max_steps, 1_024);
    let still = guarded.capture_raw_still().expect("one still");
    assert!(still.shutter_actuated);
    assert!(!still.is_native_raw);
    assert!(matches!(
        guarded.capture_raw_still(),
        Err(TetherError::SafetyViolation {
            kind: SafetyViolationKind::ShutterBudgetExceeded,
            ..
        })
    ));

    // Unregistered lens swap fails closed on acknowledge_lens_swap.
    {
        let mut s = shared.lock().unwrap();
        s.range_min_mm = 35;
        s.range_max_mm = 100;
        s.focal_mm = 35;
    }
    assert!(matches!(
        guarded.health(),
        Err(TetherError::LensChanged { .. })
    ));
    assert!(matches!(
        guarded.acknowledge_lens_swap(),
        Err(TetherError::SafetyViolation {
            kind: SafetyViolationKind::LensMismatch,
            ..
        })
    ));
}
