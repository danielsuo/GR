// Autofocus Lab — Interactive Multi-Camera Autofocus Comparison
// Zero external dependencies, zero inline style mutations (strict CSP style-src 'self'),
// single-source-of-truth rendering & telemetry driven by gr_af_lab_wasm.wasm.

const DEFAULT_SEED_LO = 20261227;
const DEFAULT_SEED_HI = 0;
const TELEM_GLOBAL = 64;
const TELEM_SYS = 122;
const LV_W = 128;
const LV_H = 96;
const LV_BYTES = LV_W * LV_H * 3;
const PHYSICS_DT_MS = 1000 / 60;
const TAP_SLOP_PX = 10;
const HOLD_LOCK_MS = 450;
const DOUBLE_TAP_MS = 300;
const CLICK_SHUTTER_MS = 280;
const SPLIT_GRAB_PX = 28;
const TIMELINE_CAP = 180;

const STANDARD_STOPS = [1.4, 2.0, 2.8, 4.0, 5.6, 8.0, 11, 16, 22];

const SCENES = [
  {
    idx: 0,
    short: "Daylight Portrait",
    name: "Daylight Street Portrait",
    desc: "Eye, face, café terrace, and distant street in bright sun",
    defaultLight: 12.5,
    dynamic: false,
  },
  {
    idx: 1,
    short: "Close-Up to Street",
    name: "Close-Up to Street Jump",
    desc: "Starts at close range and jumps out to a street portrait",
    defaultLight: 11.5,
    dynamic: false,
  },
  {
    idx: 2,
    short: "Outer Corner",
    name: "Outer Corner Subject",
    desc: "Face outside central phase zone; body crosses inner zone",
    defaultLight: 11.0,
    dynamic: false,
  },
  {
    idx: 3,
    short: "Fence & Clutter",
    name: "Foreground Fence & Glasses",
    desc: "Portrait behind a close chain-link fence and glasses",
    defaultLight: 11.5,
    dynamic: false,
  },
  {
    idx: 4,
    short: "Approaching Walk",
    name: "Approaching Walk & Pole",
    desc: "Continuous lateral and depth walk behind a close streetlamp pole",
    defaultLight: 11.0,
    dynamic: true,
  },
  {
    idx: 5,
    short: "Whip-Pan & Reframe",
    name: "Handheld Whip-Pan & Reframe",
    desc: "Outer-corner reframe with periodic camera whip-pan and recovery",
    defaultLight: 11.5,
    dynamic: true,
  },
  {
    idx: 6,
    short: "Dim Bar",
    name: "Dim Bar & Night Street",
    desc: "Candlelit portrait with bright bistro sign and hand tremor",
    defaultLight: -1.5,
    dynamic: false,
  },
  {
    idx: 7,
    short: "Blinds & Wall",
    name: "Blinds, Stripes & Blank Wall",
    desc: "Horizontal blinds, repeating vertical slats, or smooth wall",
    defaultLight: 9.5,
    dynamic: false,
  },
  {
    idx: 8,
    short: "Pillar & Crossover",
    name: "Pillar & Crowd Crossover",
    desc: "Two walkers cross at different depths plus solid stone pillar — tap either",
    defaultLight: 10.5,
    dynamic: true,
    dedicatedTracking: true,
  },
  {
    idx: 9,
    short: "Sprint & Stop",
    name: "Erratic Sprint & Stop",
    desc: "Fast lateral zig-zag with sudden 4.2 m to 0.95 m depth sprints and stops",
    defaultLight: 11.0,
    dynamic: true,
    dedicatedTracking: true,
  },
  {
    idx: 10,
    short: "Walk Behind Fence",
    name: "Walk Behind Fence",
    desc: "Continuous 3.4 m to 1.5 m walk behind a foreground chain-link fence",
    defaultLight: 10.5,
    dynamic: true,
    dedicatedTracking: true,
  },
  {
    idx: 11,
    short: "Dim Cafe Walk",
    name: "Dim Cafe Walk",
    desc: "Low-light walk across warm café pendant lamps and twilight reflections",
    defaultLight: 0.5,
    dynamic: true,
    dedicatedTracking: true,
  },
];

// Grouped Scene menu ordering: Still & Obstacles (6) and Dynamic Tracking (6, flagship first).
const SCENE_GROUPS = [
  { heading: "Still & Obstacles", indices: [0, 1, 2, 3, 6, 7] },
  { heading: "Dynamic Tracking", indices: [8, 9, 10, 11, 4, 5] },
];

const FLAGSHIP_TRACKING_SCENE = 8;

const PRESET_SHORT = [
  "Stock",
  "Contrast Only",
  "Hybrid Phase",
  "Stock + Mask",
  "Focus Loop",
  "Whole-System",
  "Whole-System + Shift",
  "Ideal Mask",
  "Custom",
];

const PRESET_TOGGLES = [
  // [tracking, maskGrid, phase, cross, dfd, dark, stripe, shift] — exact parity w/ AfSystemConfig::for_preset
  [false, 16, true, false, true, false, false, 0],
  [false, 16, false, false, true, false, false, 0],
  [false, 16, true, false, true, false, false, 0],
  [true, 16, true, false, true, false, false, 0],
  [false, 16, true, false, true, true, true, 0],
  [true, 16, true, true, true, true, true, 0],
  [true, 16, true, true, true, true, true, 3],
  [true, 16, true, true, true, true, true, 0],
];

const OVERLAY_KEYS = ["off", "mask", "tracker", "phase", "peaking", "curve"];

const OVERLAY_META = {
  off: { short: "Off", legend: "" },
  mask: {
    short: "Mask",
    legend: "Green = kept subject · Coral stripes = ignored foreground obstacle",
  },
  tracker: {
    short: "Tracker",
    legend: "Eye, face, and body priority frames with tracked identity and motion",
  },
  phase: {
    short: "Phase & Shift",
    legend: "Dashed frame = phase zone · Gold arc = borrowed depth · Bar = sensor shift",
  },
  peaking: {
    short: "Peaking",
    legend: "Bright cyan highlights trace edges currently in sharp optical focus",
  },
  curve: {
    short: "Curve",
    legend: "Focus confidence from close-up to infinity (line = current focus)",
  },
};

const MODE_NAMES = ["Single", "Continuous", "Snap", "Tracking"];

const PRIMARY_PORTRAIT_PALETTE = {
  hair: [48, 37, 30],
  hairBack: [44, 34, 28],
  hairStrand: [88, 68, 54],
  brow: [56, 42, 34],
  skinHi: [232, 184, 150],
  skinMid: [214, 164, 130],
  skinLo: [178, 132, 102],
  neckTop: [170, 128, 100],
  neckBot: [192, 146, 116],
  iris: [96, 68, 46],
  nose: [168, 122, 94],
  lip: [174, 108, 96],
  collarDay: [148, 108, 82],
  collarNight: [86, 76, 74],
  coatDay: [48, 60, 78],
  coatNight: [44, 56, 74],
};

// Exact 1:1 parity with `SECONDARY_PORTRAIT_PALETTE` in `sim/wasm/src/scene.rs`:
// warm silver-sand hair, deeper bronze skin, cool ice scarf, tailored burgundy-crimson coat.
const SECONDARY_PORTRAIT_PALETTE = {
  hair: [222, 216, 202],
  hairBack: [198, 192, 178],
  hairStrand: [242, 238, 228],
  brow: [76, 62, 50],
  skinHi: [196, 144, 110],
  skinMid: [176, 126, 94],
  skinLo: [144, 102, 74],
  neckTop: [138, 98, 72],
  neckBot: [158, 114, 84],
  iris: [64, 82, 72],
  nose: [134, 92, 68],
  lip: [146, 84, 78],
  collarDay: [204, 224, 232],
  collarNight: [154, 172, 182],
  coatDay: [152, 34, 74],
  coatNight: [118, 28, 60],
};

const TARGET_NAMES = [
  "Focus area",
  "Left eye",
  "Right eye",
  "Face",
  "Head",
  "Person",
  "Tapped point",
];

const SOURCE_NAMES = [
  "subject-masked phase",
  "repeating-pattern probe",
  "borrowed body phase",
  "masked contrast peak",
  "masked defocus step",
  "reframe distance memory",
  "subject size estimate",
  "no clear signal",
];

const SHIFT_PROV_NAMES = [
  "Off",
  "Built-in shift",
  "Experimental shift",
  "Simulated stage",
  "Disabled",
];

const SHIFT_MODE_NAMES = [
  "Off (motor only)",
  "Lateral shake cancel",
  "Micro-dither (±20 µm)",
  "3-axis vernier (±160 µm)",
];

// Exact 1:1 plain-English labels for all 15 `WakeRestDecision` variants (`0..=14`).
const WAKE_NAMES = [
  "Zero-idle sleep",
  "Quiet park wait",
  "Parked at home",
  "Park paused (motion)",
  "Active half-press",
  "Detecting camera lift",
  "Lift pre-focus ready",
  "Lift pre-focus set",
  "Lift window slept",
  "Pan sleep",
  "Standby ready",
  "Standby focus trim",
  "Holding (tiny change)",
  "Holding (power cap)",
  "Holding (no signal)",
];

const LAYER_NAMES = [
  "subject",
  "distant background",
  "glasses",
  "chain fence",
  "branches",
  "window glare",
  "passing pole",
  "midground café",
  "foreground table",
  "crossing walker",
];

// ---- Application state ----
const state = {
  wasm: null,
  mem: null,
  cameras: [],
  cameraIdx: 0,
  sceneIdx: 0,
  patternIdx: 0,
  obstacleBits: 0,
  presetA: 0,
  presetB: 6,
  modeIdx: 0,
  batteryIdx: 0,
  apertureOverride: null,
  lightOverride: null,
  hwPhasePct: null,
  hwMotorScale: 1.0,
  hwShiftCap: 0,
  overlay: "off",
  viewMode: window.innerWidth > 1024 ? "dual" : "split",
  userPickedView: false,
  singleSide: "b",
  splitRatio: 0.5,
  playing: true,
  motionSpeed: 1.0,
  theme: "light",
  openPopover: null,
  drawerOpen: false,
  activeTab: "compare",
  loupeOpen: false,
  panX: 0,
  panY: 0,
  tapPulseMs: -1e9,
  lastTapTime: 0,
  lastTapClient: [0, 0],
  shutterHolding: false,
  shutterDownMs: 0,
  spaceHeld: false,
  batchRunning: false,
  batchScope: 0,
  batchTotal: 100,
  batchDone: 0,
  batchSeed: DEFAULT_SEED_LO,
  customMediaKind: null,
  customSourceCanvas: null,
  webcamStream: null,
  prevRafMs: 0,
  simAccumMs: 0,
  frameCount: 0,
  timeline: [],
  toastTimer: 0,
  personHeadLoaded: false,
  maskHeadLoaded: false,
  reducedMotion: window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches ?? false,
};

// ---- Reusable offscreen rendering buffers (zero per-frame DOM allocations) ----
const sceneBufA = document.createElement("canvas");
const sceneBufB = document.createElement("canvas");
const layerBuf = document.createElement("canvas");
const peakBuf = document.createElement("canvas");
peakBuf.width = 240;
peakBuf.height = 180;
const peakOut = document.createElement("canvas");
peakOut.width = 240;
peakOut.height = 180;
const peakCtx = peakBuf.getContext("2d", { willReadFrequently: true });
const peakOutCtx = peakOut.getContext("2d");
const peakImg = peakOutCtx.createImageData(240, 180);
const resampleBuf = document.createElement("canvas");
resampleBuf.width = LV_W;
resampleBuf.height = LV_H;
const resampleCtx = resampleBuf.getContext("2d", { willReadFrequently: true });

// Pre-baked organic monochrome sensor grain tile (128x128) for smooth low-light rendering.
const grainTile = document.createElement("canvas");
grainTile.width = 128;
grainTile.height = 128;
(function buildGrainTile() {
  const gctx = grainTile.getContext("2d");
  const img = gctx.createImageData(128, 128);
  let s = 1374772973;
  for (let i = 0; i < img.data.length; i += 4) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    const v = (s >>> 24) & 255;
    const delta = Math.abs(v - 128);
    const hi = v > 128 ? 255 : 0;
    img.data[i] = hi;
    img.data[i + 1] = hi;
    img.data[i + 2] = hi;
    img.data[i + 3] = Math.min(255, Math.round(delta * 1.65));
  }
  gctx.putImageData(img, 0, 0);
})();

const $ = (id) => document.getElementById(id);

const dom = {
  shell: $("app-shell"),
  btnCamera: $("btn-camera"),
  lblCamera: $("lbl-camera"),
  btnScene: $("btn-scene"),
  lblScene: $("lbl-scene"),
  btnLab: $("btn-lab"),
  btnExposure: $("btn-exposure"),
  lblExposure: $("lbl-exposure"),
  btnAuto: $("btn-auto"),
  btnShutter: $("btn-shutter"),
  btnTracking: $("btn-tracking"),
  btnOverlay: $("btn-overlay"),
  lblOverlay: $("lbl-overlay"),
  dualGrid: $("dual-grid"),
  singleWrap: $("single-wrap"),
  vfA: $("vf-a"),
  vfB: $("vf-b"),
  vfSplit: $("vf-split"),
  pillDualA: $("pill-dual-a"),
  dotDualA: $("dot-dual-a"),
  txtDualA: $("txt-dual-a"),
  pillDualB: $("pill-dual-b"),
  dotDualB: $("dot-dual-b"),
  txtDualB: $("txt-dual-b"),
  pillSplitA: $("pill-split-a"),
  dotSplitA: $("dot-split-a"),
  txtSplitA: $("txt-split-a"),
  pillSplitB: $("pill-split-b"),
  dotSplitB: $("dot-split-b"),
  txtSplitB: $("txt-split-b"),
  hudDualA: $("hud-dual-a"),
  hudDualB: $("hud-dual-b"),
  hudSplitA: $("hud-split-a"),
  hudSplitB: $("hud-split-b"),
  legend: $("overlay-legend"),
  flash: $("shutter-flash"),
  toast: $("status-toast"),
  scrim: $("scrim"),
  popCamera: $("pop-camera"),
  popScene: $("pop-scene"),
  popExposure: $("pop-exposure"),
  popOverlay: $("pop-overlay"),
  camList: $("cam-list"),
  hwPhase: $("hw-phase"),
  valHwPhase: $("val-hw-phase"),
  hwMotor: $("hw-motor"),
  valHwMotor: $("val-hw-motor"),
  hwShiftCap: $("hw-shift-cap"),
  btnHwReset: $("btn-hw-reset"),
  sceneList: $("scene-list"),
  patternBlock: $("pattern-block"),
  chipObsPole: $("chip-obs-pole"),
  btnWhipPan: $("btn-whip-pan"),
  btnSceneReset: $("btn-scene-reset"),
  inputPhoto: $("input-photo"),
  btnWebcam: $("btn-webcam"),
  btnClearMedia: $("btn-clear-media"),
  mediaStatus: $("media-status"),
  dialAperture: $("dial-aperture"),
  valAperture: $("val-aperture"),
  apertureStops: $("aperture-stops"),
  dialLight: $("dial-light"),
  valLight: $("val-light"),
  btnLightDefault: $("btn-light-default"),
  drawer: $("lab-drawer"),
  btnLabClose: $("btn-lab-close"),
  singleSideRow: $("single-side-row"),
  selPresetA: $("sel-preset-a"),
  selPresetB: $("sel-preset-b"),
  btnPlay: $("btn-play"),
  btnExpPause: $("btn-exp-pause"),
  btnResetAll: $("btn-reset-all"),
  selMaskGrid: $("sel-mask-grid"),
  selShiftMode: $("sel-shift-mode"),
  lblShiftProv: $("lbl-shift-prov"),
  selBattery: $("sel-battery"),
  whyA: $("why-a"),
  whyB: $("why-b"),
  st1: $("st-1"),
  st2: $("st-2"),
  st3: $("st-3"),
  st4: $("st-4"),
  dofCanvas: $("dof-canvas"),
  timelineCanvas: $("timeline-canvas"),
  inspectTrackBlock: $("inspect-track-block"),
  trackHealthCanvas: $("track-health-canvas"),
  trackHealthSummary: $("track-health-summary"),
  inspectTbody: $("inspect-tbody"),
  btnBatchRun: $("btn-batch-run"),
  btnBatchCancel: $("btn-batch-cancel"),
  batchProgressWrap: $("batch-progress-wrap"),
  batchProgress: $("batch-progress"),
  batchProgressText: $("batch-progress-text"),
  batchResults: $("batch-results"),
  batchSummary: $("batch-summary"),
  batchTbody: $("batch-tbody"),
  weightsStatus: $("weights-status"),
  inputPersonW: $("input-person-w"),
  inputMaskW: $("input-mask-w"),
  engineStatus: $("engine-status"),
  loupeModal: $("loupe-modal"),
  btnLoupeClose: $("btn-loupe-close"),
  btnLoupeDone: $("btn-loupe-done"),
  loupeSub: $("loupe-subtitle"),
  loupeA: $("loupe-a"),
  loupeB: $("loupe-b"),
  loupeCapA: $("loupe-cap-a"),
  loupeCapB: $("loupe-cap-b"),
  webcamVideo: $("webcam-video"),
};

// ---- Engine views & JSON reader ----
function telemView() {
  const ptr = state.wasm.lab_telem_ptr();
  const len = state.wasm.lab_telem_len();
  return new Float32Array(state.mem.buffer, ptr, len);
}

function maskView() {
  const ptr = state.wasm.lab_mask_ptr();
  const len = state.wasm.lab_mask_len();
  return new Uint8Array(state.mem.buffer, ptr, len);
}

function readJson(byteLen) {
  const ptr = state.wasm.lab_json_ptr();
  const bytes = new Uint8Array(state.mem.buffer, ptr, byteLen);
  return JSON.parse(new TextDecoder().decode(bytes));
}

function readCurve(side) {
  const n = state.wasm.lab_curve_copy(side);
  if (!n) return [];
  return readJson(n);
}

function uploadBytes(u8) {
  const cap = state.wasm.lab_upload_cap();
  if (u8.byteLength > cap) return false;
  const ptr = state.wasm.lab_upload_ptr();
  new Uint8Array(state.mem.buffer, ptr, u8.byteLength).set(u8);
  return true;
}

function currentCam() {
  return (
    state.cameras[state.cameraIdx] || {
      index: 0,
      id: "ricoh_gr4",
      vendor: "Ricoh",
      name: "Ricoh GR IV",
      lensName: "GR Lens 18.3mm f/2.8",
      sensorFormat: "Crop sensor",
      focalMm: 18.3,
      equiv35Mm: 28,
      minF: 2.8,
      maxF: 16,
      phaseAreaPct: 64,
      phaseKind: "masked_1d",
      hasIbis: true,
      ibisMaxUm: 650,
      ratedShots: 250,
    }
  );
}

// ---- Plain-English formatters (zero sentinels, zero acronyms) ----
function fmtDist(m) {
  if (!Number.isFinite(m) || m <= 0) return "—";
  if (m >= 35) return "∞";
  if (m >= 10) return `${m.toFixed(1)} m`;
  return `${m.toFixed(2)} m`;
}

function fmtF(f) {
  if (!Number.isFinite(f) || f <= 0) return "f/2.8";
  return f >= 10 ? `f/${Math.round(f)}` : `f/${f.toFixed(1)}`;
}

function fmtMs(ms) {
  if (ms === null || ms === undefined || !Number.isFinite(ms) || ms <= 0) return "—";
  if (ms < 9.95) return `${ms.toFixed(1)} ms`;
  return `${Math.round(ms)} ms`;
}

function fmtMsCompact(ms, withUnit = true) {
  if (ms === null || ms === undefined || !Number.isFinite(ms) || ms <= 0) return "—";
  const u = withUnit ? "ms" : "";
  if (ms < 9.95) return `${ms.toFixed(1)}${u}`;
  if (withUnit && ms >= 1000) return `${(ms / 1000).toFixed(1)}s`;
  return `${Math.round(ms)}${u}`;
}

function fmtDeltaMs(idMs, settleMs) {
  if (
    idMs === null ||
    settleMs === null ||
    !Number.isFinite(idMs) ||
    !Number.isFinite(settleMs) ||
    idMs <= 0 ||
    settleMs <= 0
  ) {
    return "—";
  }
  const d = Math.max(0, settleMs - idMs);
  if (d < 9.95) return `+${d.toFixed(1)} ms`;
  return `+${Math.round(d)} ms`;
}

function fmtCm(cm, compact = false) {
  if (cm === null || cm === undefined || !Number.isFinite(cm) || cm < 0) return "—";
  const sp = compact ? "" : " ";
  if (cm >= 200) return `${(cm / 100).toFixed(1)}${sp}m`;
  return `${Math.round(cm)}${sp}cm`;
}

function isTrackingHudVisible() {
  if (state.modeIdx === 3) return true;
  if (state.modeIdx === 1 && !state.customMediaKind && Boolean(SCENES[state.sceneIdx]?.dynamic)) {
    return true;
  }
  return false;
}

function fmtPct(p) {
  if (!Number.isFinite(p) || p < 0) return "—";
  return `${Math.round(Math.max(0, Math.min(100, p)))}%`;
}

function lightWord(ev) {
  if (ev <= -2.6) return "Night";
  if (ev <= 0.5) return "Dim bar";
  if (ev <= 3.5) return "Dusk";
  if (ev <= 7.0) return "Indoor";
  if (ev <= 10.5) return "Overcast";
  if (ev <= 13.6) return "Daylight";
  return "Bright sun";
}

function fmtSignedLight(ev) {
  const s = ev >= 0 ? `+${ev.toFixed(1)}` : ev.toFixed(1);
  return `${lightWord(ev)} (${s})`;
}

function displayCameraName(name) {
  return String(name || "")
    .replace(/\bCDAF\b/g, "Contrast")
    .replace(/\bAPS-C\b/g, "Crop")
    .replace(/\bFF\b/g, "Full-Frame")
    .replace(/\bDMC-/g, "")
    .replace(/\s+OIS\s+PZ\b/g, "")
    .replace(/\s+R\s+WR\b/g, "")
    .trim();
}

function displaySensorFormat(fmt) {
  if (fmt === "APS-C") return "Crop sensor";
  if (fmt === "Full-Frame") return "Full-frame";
  if (fmt === "Micro Four Thirds") return "Four Thirds";
  return fmt || "Sensor";
}

function shortCameraTitle(cam, compact = false) {
  let clean = displayCameraName(cam.name)
    .replace(/^Reference\s+/i, "Ref ")
    .replace(/\s+Lumix\b/i, "")
    .replace(/\s+Full-Frame\b/i, "")
    .replace(/\s*\([^)]*\)/g, "")
    .replace(/\s+\+\s+.*$/, "")
    .replace(/\s+Compact\s+Contrast$/i, " Contrast")
    .replace(/\s+Dual-Pixel$/i, "")
    .trim();
  if (compact) {
    clean = clean
      .replace(/^(?:Ricoh|Fujifilm|Panasonic)\s+/i, "")
      .replace(/\s+f\/\d+(?:\.\d+)?$/i, "")
      .trim();
  }
  return `${clean} · ${Math.round(cam.equiv35Mm)}mm`;
}

function phaseDescription(cam) {
  if (cam.phaseKind === "contrast_only" || cam.phaseAreaPct < 0.5) {
    return cam.maxContrastHz >= 200
      ? `${Math.round(cam.maxContrastHz)}/s contrast focus`
      : "Contrast focus only";
  }
  if (cam.phaseKind === "dual_pixel") {
    return `${Math.round(cam.phaseAreaPct)}% full-sensor phase`;
  }
  if (cam.phaseKind === "quad_pd") {
    return `${Math.round(cam.phaseAreaPct)}% cross-direction phase`;
  }
  return `${Math.round(cam.phaseAreaPct)}% phase zone`;
}

// ---- Exact lighting curve parity with sim/wasm/src/scene.rs ----
function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function evToneGain(ev) {
  const x = clamp((ev + 4.0) / 19.0, 0, 1);
  return clamp(0.11 + 0.99 * Math.pow(x, 0.82), 0.11, 1.1);
}

function evNightBlend(ev) {
  const t = clamp((4.5 - ev) / 7.5, 0, 1);
  return t * t * (3 - 2 * t);
}

function toneRgb(r, g, b, gain, night) {
  const amb = clamp(1 - 0.32 * night, 0.62, 1);
  const rn = clamp(1 - 0.22 * night, 0.7, 1) * amb;
  const gn = clamp(1 - 0.1 * night, 0.82, 1) * amb;
  const bn = clamp(1 + 0.18 * night, 1, 1.22) * amb;
  return [
    clamp(Math.round(r * gain * rn), 0, 255),
    clamp(Math.round(g * gain * gn), 0, 255),
    clamp(Math.round(b * gain * bn), 0, 255),
  ];
}

function rgbCss(rgb, a = 1) {
  return a >= 0.999
    ? `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`
    : `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${a.toFixed(3)})`;
}

function lerp(a, b, t) {
  return a + (b - a) * clamp(t, 0, 1);
}

// ---- Exact world plane rectangles matching sim/wasm/src/scene.rs ----
function foregroundRect(kind, panX, panY, custom) {
  if (custom || kind === 7) return null;
  const px = panX * 1.15;
  const py = panY * 1.15;
  const b = kind === 1 ? [0.05, 0.72, 0.28, 0.99] : [0.04, 0.78, 0.25, 0.99];
  return [b[0] + px, b[1] + py, b[2] + px, b[3] + py];
}

function midgroundRect(kind, panX, panY, custom) {
  if (custom || kind === 7) return null;
  const px = panX * 0.88;
  const py = panY * 0.88;
  const b =
    kind === 2
      ? [0.1, 0.42, 0.38, 0.84]
      : kind === 6 || kind === 11
        ? [0.06, 0.44, 0.32, 0.86]
        : [0.7, 0.4, 0.97, 0.84];
  return [b[0] + px, b[1] + py, b[2] + px, b[3] + py];
}

function neonRect(kind, panX, panY, custom) {
  if (custom || (kind !== 6 && kind !== 11)) return null;
  const px = panX * 0.8;
  const py = panY * 0.8;
  return [0.68 + px, 0.16 + py, 0.86 + px, 0.3 + py];
}

// ---- Isotropic 4:3 viewfinder framing & per-plane optical blur helper ----
const SCENE_ASPECT = 4 / 3;
let activeSceneXf = null;

function stageTransform(viewW, viewH, kind = 0) {
  const vw = Math.max(1, viewW);
  const vh = Math.max(1, viewH);
  // Uniform isotropic 4:3 cover scale: zero aspect-ratio distortion on desktop dual/split,
  // tablet, and portrait phone while filling 100% of the live viewfinder canvas.
  const scale = Math.max(vw / SCENE_ASPECT, vh);
  const sw = scale * SCENE_ASPECT;
  const sh = scale;
  const focusX = kind === 2 ? 0.68 : 0.5;
  const focusY = kind === 2 ? 0.36 : 0.44;
  const ox = clamp(vw * 0.5 - focusX * sw, vw - sw, 0);
  const oy = clamp(vh * 0.5 - focusY * sh, vh - sh, 0);
  return { vw, vh, sw, sh, ox, oy };
}

function cssFontPx(cssPx, dpr) {
  // Guarantees every drawn canvas label renders at >= 12.0 CSS px on every DPR (1x, 1.5x, 2x, 3x).
  const effDpr = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
  return Math.max(12, Math.ceil(Math.max(12, cssPx) * effDpr));
}

function ensureSize(canvas, w, h) {
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
}

function drawBlurredPlane(targetCtx, w, h, blurPx, drawFn) {
  const xf = activeSceneXf || { vw: w, vh: h, sw: w, sh: h, ox: 0, oy: 0 };
  const scale = xf.sw / 640;
  const r = clamp((Number.isFinite(blurPx) ? blurPx : 0) * scale, 0, 26 * scale);
  if (r < 0.35) {
    targetCtx.save();
    targetCtx.setTransform(1, 0, 0, 1, xf.ox, xf.oy);
    targetCtx.filter = "none";
    drawFn(targetCtx);
    targetCtx.restore();
    return;
  }
  const pad = Math.min(Math.ceil(40 * Math.max(1, scale)), Math.ceil(r * 1.6));
  const bw = Math.round(xf.vw) + pad * 2;
  const bh = Math.round(xf.vh) + pad * 2;
  ensureSize(layerBuf, bw, bh);
  const lctx = layerBuf.getContext("2d");
  lctx.setTransform(1, 0, 0, 1, 0, 0);
  lctx.clearRect(0, 0, bw, bh);
  lctx.setTransform(1, 0, 0, 1, xf.ox + pad, xf.oy + pad);
  drawFn(lctx);
  targetCtx.save();
  targetCtx.setTransform(1, 0, 0, 1, 0, 0);
  targetCtx.filter = `blur(${r.toFixed(2)}px)`;
  targetCtx.drawImage(layerBuf, -pad, -pad);
  targetCtx.restore();
}

// ---- Editorial viewfinder scene renderer (exact parity w/ sim/wasm/src/scene.rs) ----
function renderOpticalScene(buf, viewW, viewH, t, sOff) {
  ensureSize(buf, viewW, viewH);
  const ctx = buf.getContext("2d");
  const kind = Math.round(t[40]);
  const xf = stageTransform(viewW, viewH, kind);
  const w = xf.sw;
  const h = xf.sh;
  activeSceneXf = xf;
  ctx.setTransform(1, 0, 0, 1, xf.ox, xf.oy);

  const ev = t[2];
  const gain = evToneGain(ev);
  const night = evNightBlend(ev);
  const subjBlur = t[sOff + 6];
  const shldBlur = t[sOff + 7];
  const midBlur = t[sOff + 8];
  const bgBlur = t[sOff + 9];
  const fenceBlur = t[sOff + 10];
  const branchBlur = t[sOff + 11];
  const glassBlur = t[sOff + 12];
  const glareBlur = t[sOff + 13];
  const poleBlur = t[sOff + 14];
  const fgBlur = t[sOff + 104];

  const pattern = Math.round(t[41]);
  const obsBits = Math.round(t[30]);
  const flags = Math.round(t[39]);
  const custom = (flags & 64) !== 0 && state.customSourceCanvas !== null;
  const panX = t[33];
  const panY = t[34];

  ctx.fillStyle = rgbCss(toneRgb(82, 92, 104, gain, night));
  ctx.fillRect(0, 0, w, h);

  if (custom) {
    drawBlurredPlane(ctx, w, h, subjBlur, (c) => {
      const src = state.customSourceCanvas;
      const srcAspect = src.width / Math.max(1, src.height);
      const dstAspect = w / Math.max(1, h);
      let dw = w;
      let dh = h;
      let dx = 0;
      let dy = 0;
      if (srcAspect > dstAspect) {
        dw = h * srcAspect;
        dx = 0.5 * (w - dw);
      } else {
        dh = w / srcAspect;
        dy = 0.5 * (h - dh);
      }
      const pad = Math.ceil(w * 0.04);
      c.drawImage(
        src,
        dx - pad + panX * w * 0.6,
        dy - pad + panY * h * 0.6,
        dw + pad * 2,
        dh + pad * 2
      );
    });
  } else if (kind === 7) {
    drawBlurredPlane(ctx, w, h, subjBlur, (c) => {
      if (pattern === 0) {
        const slats = 26;
        const slatH = h / slats;
        const shiftY = panY * h * 0.85;
        for (let i = -2; i <= slats + 2; i++) {
          const y0 = i * slatH + (shiftY % slatH);
          const g = c.createLinearGradient(0, y0, 0, y0 + slatH);
          g.addColorStop(0, rgbCss(toneRgb(234, 231, 224, gain, night)));
          g.addColorStop(0.56, rgbCss(toneRgb(204, 200, 192, gain, night)));
          g.addColorStop(0.62, rgbCss(toneRgb(62, 66, 74, gain, night)));
          g.addColorStop(1, rgbCss(toneRgb(82, 86, 94, gain, night)));
          c.fillStyle = g;
          c.fillRect(-16, y0, w + 32, slatH + 1);
        }
      } else if (pattern === 1) {
        const bars = 28;
        const barW = w / bars;
        const shiftX = panX * w * 0.85;
        for (let i = -2; i <= bars + 2; i++) {
          const x0 = i * barW + (shiftX % barW);
          const g = c.createLinearGradient(x0, 0, x0 + barW, 0);
          g.addColorStop(0, rgbCss(toneRgb(228, 223, 214, gain, night)));
          g.addColorStop(0.48, rgbCss(toneRgb(198, 192, 182, gain, night)));
          g.addColorStop(0.54, rgbCss(toneRgb(50, 54, 62, gain, night)));
          g.addColorStop(1, rgbCss(toneRgb(74, 78, 86, gain, night)));
          c.fillStyle = g;
          c.fillRect(x0, -16, barW + 1, h + 32);
        }
      } else {
        const g = c.createLinearGradient(0, 0, w, h);
        g.addColorStop(0, rgbCss(toneRgb(176, 174, 169, gain, night)));
        g.addColorStop(1, rgbCss(toneRgb(171, 169, 164, gain, night)));
        c.fillStyle = g;
        c.fillRect(-16, -16, w + 32, h + 32);
      }
    });
  } else {
    // 1. Distant sky, limestone street facades & cobblestone plane (bgBlur).
    drawBlurredPlane(ctx, w, h, bgBlur, (c) => {
      const bpx = panX * 0.8 * w;
      const bpy = panY * 0.8 * h;
      const pad = Math.ceil(Math.max(w, h) * 0.06);

      const sky = c.createLinearGradient(0, -pad, 0, h * 0.34 + bpy);
      const topR = Math.round(lerp(154, 24, night));
      const topG = Math.round(lerp(184, 30, night));
      const topB = Math.round(lerp(212, 48, night));
      const botR = Math.round(lerp(202, 42, night));
      const botG = Math.round(lerp(216, 48, night));
      const botB = Math.round(lerp(230, 68, night));
      sky.addColorStop(0, rgbCss(toneRgb(topR, topG, topB, gain, night * 0.5)));
      sky.addColorStop(1, rgbCss(toneRgb(botR, botG, botB, gain, night * 0.5)));
      c.fillStyle = sky;
      c.fillRect(-pad, -pad, w + pad * 2, h * 0.85 + pad);

      // Distant plaza facade across sky gap (x = 0.34..0.68, y = 0.21..0.82).
      const cx0 = 0.34 * w + bpx;
      const cy0 = 0.21 * h + bpy;
      const cw = 0.34 * w;
      const ch = 0.62 * h;
      c.fillStyle = rgbCss(toneRgb(152, 148, 141, gain, night));
      c.fillRect(cx0, cy0, cw, ch);
      c.fillStyle = rgbCss(toneRgb(126, 123, 118, gain, night));
      c.fillRect(cx0, cy0, cw, Math.max(2, h * 0.01));
      c.fillRect(cx0, cy0 + ch * 0.34, cw, Math.max(1.5, h * 0.006));
      for (let row = 0; row < 3; row++) {
        for (let col = 0; col < 4; col++) {
          const wx = cx0 + (0.09 + col * 0.22) * cw;
          const wy = cy0 + (0.1 + row * 0.27) * ch;
          const ww = cw * 0.12;
          const wh = ch * 0.17;
          const warmLit = night > 0.35 && (row + col) % 2 === 0;
          c.fillStyle = warmLit
            ? rgbCss([
                clamp(Math.round(lerp(96, 224, night) * clamp(gain + 0.35 * night, 0.2, 1)), 0, 255),
                clamp(Math.round(lerp(104, 174, night) * clamp(gain + 0.32 * night, 0.2, 1)), 0, 255),
                clamp(Math.round(lerp(114, 108, night) * clamp(gain + 0.25 * night, 0.2, 1)), 0, 255),
              ])
            : rgbCss(toneRgb(92, 102, 112, gain, night));
          c.fillRect(wx, wy, ww, wh);
        }
      }

      const drawWing = (x0, x1, baseRgb) => {
        const ww = x1 - x0;
        const wy = -pad;
        const wh = 0.82 * h + bpy + pad;
        c.fillStyle = rgbCss(toneRgb(baseRgb[0], baseRgb[1], baseRgb[2], gain, night));
        c.fillRect(x0, wy, ww, wh);
        c.fillStyle = rgbCss(
          toneRgb(baseRgb[0] - 22, baseRgb[1] - 20, baseRgb[2] - 18, gain, night)
        );
        for (const fy of [0.18, 0.38, 0.58]) {
          c.fillRect(x0, fy * h + bpy, ww, Math.max(2, h * 0.008));
        }
        for (let r = 0; r < 4; r++) {
          for (let k = 0; k < 3; k++) {
            const rx = x0 + (0.12 + k * 0.28) * ww;
            const ry = (0.05 + r * 0.19) * h + bpy;
            const rw = ww * 0.17;
            const rh = h * 0.115;
            const lit = night > 0.42 && (r * 3 + k) % 4 === 1;
            c.fillStyle = lit
              ? rgbCss([
                  clamp(Math.round(218 * clamp(gain + 0.36 * night, 0.25, 0.95)), 0, 255),
                  clamp(Math.round(166 * clamp(gain + 0.32 * night, 0.22, 0.9)), 0, 255),
                  clamp(Math.round(98 * clamp(gain + 0.24 * night, 0.18, 0.85)), 0, 255),
                ])
              : rgbCss(toneRgb(82, 93, 105, gain, night));
            c.fillRect(rx, ry, rw, rh);
            c.strokeStyle = rgbCss(toneRgb(166, 162, 155, gain, night), 0.7);
            c.lineWidth = Math.max(1, w * 0.0016);
            c.strokeRect(rx, ry, rw, rh);
          }
        }
      };
      drawWing(-pad, 0.35 * w + bpx, [132, 138, 145]);
      drawWing(0.67 * w + bpx, w + pad, [126, 133, 141]);

      const py0 = 0.82 * h + bpy;
      const road = c.createLinearGradient(0, py0, 0, h + pad);
      road.addColorStop(0, rgbCss(toneRgb(126, 123, 118, gain, night)));
      road.addColorStop(1, rgbCss(toneRgb(92, 90, 87, gain, night)));
      c.fillStyle = road;
      c.fillRect(-pad, py0, w + pad * 2, h - py0 + pad);
      c.fillStyle = rgbCss(toneRgb(154, 150, 143, gain, night), 0.55);
      c.fillRect(-pad, py0, w + pad * 2, Math.max(2, h * 0.006));

      // DimBarAndNight ONLY (kind === 6): warm backlit bistro sign & evening streetlamp bokeh.
      const nr = neonRect(kind, panX, panY, false);
      if (nr) {
        const nx = nr[0] * w;
        const ny = nr[1] * h;
        const nw = (nr[2] - nr[0]) * w;
        const nh = (nr[3] - nr[1]) * h;
        c.fillStyle = "rgba(255, 148, 86, 0.24)";
        c.beginPath();
        c.roundRect(nx - nw * 0.12, ny - nh * 0.18, nw * 1.24, nh * 1.36, nh * 0.25);
        c.fill();
        c.fillStyle = "rgb(46, 26, 30)";
        c.beginPath();
        c.roundRect(nx, ny, nw, nh, nh * 0.14);
        c.fill();
        c.strokeStyle = "rgb(252, 178, 108)";
        c.lineWidth = Math.max(2, w * 0.0036);
        c.stroke();
        c.fillStyle = "rgb(255, 214, 156)";
        c.fillRect(nx + nw * 0.14, ny + nh * 0.34, nw * 0.72, Math.max(2, nh * 0.11));
        c.fillStyle = "rgb(246, 128, 112)";
        c.fillRect(nx + nw * 0.24, ny + nh * 0.58, nw * 0.52, Math.max(2, nh * 0.09));

        for (const [lx, ly, lr, col] of [
          [0.2, 0.28, 0.015, "rgba(255, 206, 138, 0.78)"],
          [0.42, 0.26, 0.012, "rgba(255, 184, 112, 0.65)"],
          [0.88, 0.44, 0.016, "rgba(255, 196, 128, 0.72)"],
        ]) {
          c.fillStyle = col;
          c.beginPath();
          c.arc(lx * w + bpx, ly * h + bpy, lr * Math.min(w, h), 0, Math.PI * 2);
          c.fill();
        }
      }
    });

    // 2. Midground café storefront & spruce-green striped awning (midBlur).
    const mg = midgroundRect(kind, panX, panY, false);
    if (mg) {
      drawBlurredPlane(ctx, w, h, midBlur, (c) => {
        const mx = mg[0] * w;
        const my = mg[1] * h;
        const mw = (mg[2] - mg[0]) * w;
        const mh = (mg[3] - mg[1]) * h;
        const awnH = mh * 0.22;

        c.fillStyle = rgbCss(toneRgb(92, 84, 76, gain, night));
        c.fillRect(mx, my + awnH, mw, mh - awnH);

        const wx = mx + mw * 0.08;
        const wy = my + awnH + mh * 0.08;
        const ww = mw * 0.84;
        const wh = mh * 0.56;
        const wg = c.createLinearGradient(wx, wy, wx, wy + wh);
        if (night > 0.45) {
          const k = clamp(gain + 0.3 * night, 0.24, 0.9);
          wg.addColorStop(
            0,
            `rgb(${Math.round(176 * k)},${Math.round(134 * k)},${Math.round(88 * k)})`
          );
          wg.addColorStop(
            1,
            `rgb(${Math.round(112 * k)},${Math.round(82 * k)},${Math.round(56 * k)})`
          );
        } else {
          wg.addColorStop(0, rgbCss(toneRgb(166, 152, 132, gain, night)));
          wg.addColorStop(1, rgbCss(toneRgb(118, 108, 94, gain, night)));
        }
        c.fillStyle = wg;
        c.fillRect(wx, wy, ww, wh);
        c.strokeStyle = rgbCss(toneRgb(214, 206, 192, gain, night));
        c.lineWidth = Math.max(1.5, w * 0.0024);
        c.strokeRect(wx, wy, ww, wh);
        c.beginPath();
        c.moveTo(wx + ww * 0.5, wy);
        c.lineTo(wx + ww * 0.5, wy + wh);
        c.moveTo(wx, wy + wh * 0.48);
        c.lineTo(wx + ww, wy + wh * 0.48);
        c.stroke();

        const stripes = 8;
        const sw = mw / stripes;
        for (let i = 0; i < stripes; i++) {
          c.fillStyle =
            i % 2 === 0
              ? rgbCss(toneRgb(54, 106, 86, gain, night))
              : rgbCss(toneRgb(226, 218, 200, gain, night));
          c.fillRect(mx + i * sw, my, sw + 0.8, awnH);
        }
        c.fillStyle = rgbCss(toneRgb(38, 76, 62, gain, night));
        c.fillRect(mx, my + awnH - Math.max(2, awnH * 0.14), mw, Math.max(2, awnH * 0.14));
      });
    }

    if (kind === 11) {
      // Exact 1:1 parity with `CAFE_BOKEH_LIGHTS` (pan * 0.80, background plane) in `scene.rs`.
      drawBlurredPlane(ctx, w, h, bgBlur, (c) => {
        for (const [bx, by, br] of [
          [0.16, 0.2, 0.03],
          [0.31, 0.16, 0.026],
          [0.48, 0.22, 0.032],
          [0.64, 0.17, 0.028],
          [0.79, 0.21, 0.034],
          [0.88, 0.3, 0.025],
        ]) {
          const lx = (bx + panX * 0.8) * w;
          const ly = (by + panY * 0.8) * h;
          const lr = Math.max(6, br * w);
          const lg = c.createRadialGradient(lx, ly, lr * 0.12, lx, ly, lr);
          lg.addColorStop(0, "rgba(255,214,138,0.90)");
          lg.addColorStop(0.58, "rgba(250,196,114,0.48)");
          lg.addColorStop(1, "rgba(250,196,114,0)");
          c.fillStyle = lg;
          c.beginPath();
          c.arc(lx, ly, lr, 0, Math.PI * 2);
          c.fill();
        }
      });
    }

    // 3. Portrait subject(s): primary walker (and in Pillar & Crowd Crossover, secondary crossing
    //    walker at exact Rust telemetry coordinates & depth), sorted back-to-front by distance!
    const subjGain = clamp(gain + 0.13 * night, 0.24, 1.1);
    const coatGain = clamp(gain * (1 - 0.3 * night), 0.11, 1.08);
    const sc = (r, g, b, k = subjGain) =>
      `rgb(${clamp(Math.round(r * k), 0, 255)},${clamp(Math.round(g * k), 0, 255)},${clamp(Math.round(b * k), 0, 255)})`;

    const drawPortraitFigure = (faceNorm, torsoNorm, headBlur, torsoBlur, pal) => {
      const fx = faceNorm[0] * w;
      const fy = faceNorm[1] * h;
      const fw = faceNorm[2] * w;
      const fh = faceNorm[3] * h;
      const fcx = fx + 0.5 * fw;
      const fcy = fy + 0.5 * fh;

      const tx = torsoNorm[0] * w;
      const ty = torsoNorm[1] * h;
      const tw = torsoNorm[2] * w;
      const th = torsoNorm[3] * h;
      const tcx = tx + 0.5 * tw;

      drawBlurredPlane(ctx, w, h, torsoBlur, (c) => {
        const neckW = Math.max(fw * 0.34, fh * 0.22);
        const neckTop = fy + fh * 0.82;
        const neckBot = ty + th * 0.16;
        const neckGrad = c.createLinearGradient(0, neckTop, 0, neckBot);
        neckGrad.addColorStop(0, sc(pal.neckTop[0], pal.neckTop[1], pal.neckTop[2], gain));
        neckGrad.addColorStop(1, sc(pal.neckBot[0], pal.neckBot[1], pal.neckBot[2], gain));
        c.beginPath();
        c.moveTo(fcx - neckW * 0.5, neckTop);
        c.lineTo(fcx + neckW * 0.5, neckTop);
        c.lineTo(tcx + neckW * 0.58, neckBot);
        c.lineTo(tcx - neckW * 0.58, neckBot);
        c.closePath();
        c.fillStyle = neckGrad;
        c.fill();

        const rc = Math.round(lerp(pal.coatDay[0], pal.coatNight[0], night * 0.5));
        const gc = Math.round(lerp(pal.coatDay[1], pal.coatNight[1], night * 0.5));
        const bc = Math.round(lerp(pal.coatDay[2], pal.coatNight[2], night * 0.5));
        const cg = c.createLinearGradient(tx, ty, tx + tw, ty + th);
        cg.addColorStop(0, sc(rc + 16, gc + 16, bc + 18, coatGain));
        cg.addColorStop(0.55, sc(rc, gc, bc, coatGain));
        cg.addColorStop(1, sc(rc - 14, gc - 16, bc - 18, coatGain));
        c.beginPath();
        c.moveTo(tx, ty + th);
        c.quadraticCurveTo(tx + tw * 0.02, ty + th * 0.12, tcx - neckW * 0.55, ty);
        c.lineTo(tcx + neckW * 0.55, ty);
        c.quadraticCurveTo(tx + tw * 0.98, ty + th * 0.12, tx + tw, ty + th);
        c.closePath();
        c.fillStyle = cg;
        c.fill();

        c.save();
        c.clip();
        c.strokeStyle = sc(rc - 18, gc - 20, bc - 22, coatGain);
        c.lineWidth = Math.max(1.2, w * 0.002);
        c.beginPath();
        c.moveTo(tcx - neckW * 0.52, ty);
        c.lineTo(tcx, ty + th * 0.44);
        c.lineTo(tcx + neckW * 0.52, ty);
        c.moveTo(tcx, ty + th * 0.44);
        c.lineTo(tcx, ty + th);
        c.stroke();
        c.strokeStyle = `rgba(255,245,235,${(0.065 * clamp(gain, 0.3, 1)).toFixed(3)})`;
        c.lineWidth = 1;
        const step = Math.max(5, Math.round(tw * 0.045));
        for (let x = tx; x < tx + tw; x += step) {
          c.beginPath();
          c.moveTo(x, ty);
          c.lineTo(x - th * 0.12, ty + th);
          c.stroke();
        }
        c.restore();

        const collarCx = fx + fw * 0.5;
        const sr = Math.round(lerp(pal.collarDay[0], pal.collarNight[0], night * 0.5));
        const sg = Math.round(lerp(pal.collarDay[1], pal.collarNight[1], night * 0.5));
        const sb = Math.round(lerp(pal.collarDay[2], pal.collarNight[2], night * 0.5));
        c.fillStyle = sc(sr, sg, sb, coatGain);
        c.beginPath();
        c.moveTo(collarCx - neckW * 0.6, ty + 1);
        c.quadraticCurveTo(
          collarCx,
          ty + Math.min(th * 0.22, h * 0.036),
          collarCx + neckW * 0.6,
          ty + 1
        );
        c.lineTo(collarCx + neckW * 0.46, ty);
        c.lineTo(collarCx - neckW * 0.46, ty);
        c.closePath();
        c.fill();
      });

      drawBlurredPlane(ctx, w, h, headBlur, (c) => {
        const ry = fh * 0.48;
        const rx = clamp(fw * 0.5, ry * 0.68, ry * 0.84);

        c.fillStyle = sc(pal.hairBack[0], pal.hairBack[1], pal.hairBack[2]);
        c.beginPath();
        c.ellipse(fcx, fcy - ry * 0.08, rx * 1.08, ry * 1.04, 0, Math.PI * 0.92, Math.PI * 2.08);
        c.fill();

        const fg = c.createRadialGradient(
          fcx - rx * 0.24,
          fcy - ry * 0.14,
          rx * 0.12,
          fcx,
          fcy,
          Math.max(rx, ry) * 1.12
        );
        fg.addColorStop(0, sc(pal.skinHi[0], pal.skinHi[1], pal.skinHi[2]));
        fg.addColorStop(0.62, sc(pal.skinMid[0], pal.skinMid[1], pal.skinMid[2]));
        fg.addColorStop(1, sc(pal.skinLo[0], pal.skinLo[1], pal.skinLo[2]));
        c.fillStyle = fg;
        c.beginPath();
        c.ellipse(fcx, fcy + ry * 0.02, rx * 0.94, ry * 0.95, 0, 0, Math.PI * 2);
        c.fill();

        c.fillStyle = sc(pal.hair[0], pal.hair[1], pal.hair[2]);
        c.beginPath();
        c.ellipse(fcx, fcy - ry * 0.56, rx * 1.01, ry * 0.5, 0, Math.PI, Math.PI * 2);
        c.quadraticCurveTo(fcx + rx * 0.86, fcy - ry * 0.28, fcx + rx * 0.93, fcy - ry * 0.08);
        c.quadraticCurveTo(fcx + rx * 0.42, fcy - ry * 0.52, fcx - rx * 0.12, fcy - ry * 0.5);
        c.quadraticCurveTo(fcx - rx * 0.62, fcy - ry * 0.48, fcx - rx * 0.94, fcy - ry * 0.1);
        c.closePath();
        c.fill();

        c.strokeStyle = sc(pal.hairStrand[0], pal.hairStrand[1], pal.hairStrand[2]);
        c.lineWidth = Math.max(1, rx * 0.024);
        for (let k = -3; k <= 3; k++) {
          c.beginPath();
          c.arc(fcx + k * rx * 0.11, fcy - ry * 0.44, rx * 0.42, Math.PI * 1.15, Math.PI * 1.78);
          c.stroke();
        }

        const eyeY = fy + fh * 0.45;
        const eyeRx = Math.max(3.2, rx * 0.195);
        const eyeRy = Math.max(2.1, eyeRx * 0.52);
        const irisR = Math.max(1.9, eyeRy * 0.92);

        for (const sgn of [-1, 1]) {
          const ex = fcx + sgn * rx * 0.35;

          c.strokeStyle = sc(pal.brow[0], pal.brow[1], pal.brow[2]);
          c.lineWidth = Math.max(1.6, ry * 0.044);
          c.lineCap = "round";
          c.beginPath();
          c.moveTo(ex - eyeRx * 1.05, eyeY - eyeRy * 2.05);
          c.quadraticCurveTo(ex, eyeY - eyeRy * 2.7, ex + eyeRx * 1.08, eyeY - eyeRy * 1.95);
          c.stroke();

          c.fillStyle = sc(242, 238, 234);
          c.beginPath();
          c.moveTo(ex - eyeRx, eyeY);
          c.quadraticCurveTo(ex, eyeY - eyeRy * 1.32, ex + eyeRx, eyeY);
          c.quadraticCurveTo(ex, eyeY + eyeRy * 1.12, ex - eyeRx, eyeY);
          c.closePath();
          c.fill();

          c.save();
          c.clip();
          c.fillStyle = sc(pal.iris[0], pal.iris[1], pal.iris[2]);
          c.beginPath();
          c.arc(ex, eyeY, irisR, 0, Math.PI * 2);
          c.fill();
          c.strokeStyle = sc(38, 28, 22);
          c.lineWidth = Math.max(0.9, irisR * 0.22);
          c.stroke();
          c.fillStyle = sc(18, 16, 16);
          c.beginPath();
          c.arc(ex, eyeY, irisR * 0.5, 0, Math.PI * 2);
          c.fill();
          c.fillStyle = sc(252, 250, 246);
          c.beginPath();
          c.arc(
            ex - irisR * 0.3,
            eyeY - irisR * 0.28,
            Math.max(0.9, irisR * 0.24),
            0,
            Math.PI * 2
          );
          c.fill();
          c.restore();

          c.strokeStyle = sc(34, 26, 22);
          c.lineWidth = Math.max(1.3, ry * 0.032);
          c.beginPath();
          c.moveTo(ex - eyeRx * 1.04, eyeY + eyeRy * 0.05);
          c.quadraticCurveTo(ex, eyeY - eyeRy * 1.34, ex + eyeRx * 1.04, eyeY + eyeRy * 0.05);
          c.stroke();
        }

        c.strokeStyle = sc(pal.nose[0], pal.nose[1], pal.nose[2]);
        c.lineWidth = Math.max(1.1, rx * 0.03);
        c.beginPath();
        c.moveTo(fcx + rx * 0.02, eyeY + eyeRy * 0.8);
        c.lineTo(fcx + rx * 0.05, fy + fh * 0.62);
        c.quadraticCurveTo(fcx, fy + fh * 0.655, fcx - rx * 0.06, fy + fh * 0.63);
        c.stroke();

        const my = fy + fh * 0.755;
        const mw = rx * 0.3;
        c.fillStyle = sc(pal.lip[0], pal.lip[1], pal.lip[2]);
        c.beginPath();
        c.moveTo(fcx - mw, my);
        c.quadraticCurveTo(fcx, my - ry * 0.06, fcx + mw, my);
        c.quadraticCurveTo(fcx, my + ry * 0.085, fcx - mw, my);
        c.closePath();
        c.fill();
      });
    };

    const people = [
      {
        dist: t[8],
        face: [t[20], t[21], t[22], t[23]],
        torso: [t[24], t[25], t[26], t[27]],
        headBlur: subjBlur,
        torsoBlur: shldBlur,
        pal: PRIMARY_PORTRAIT_PALETTE,
      },
    ];
    if (t[48] > 0.5 && t[52] > 0.01) {
      people.push({
        dist: t[49],
        face: [t[50], t[51], t[52], t[53]],
        torso: [t[54], t[55], t[56], t[57]],
        headBlur: t[sOff + 119],
        torsoBlur: t[sOff + 120],
        pal: SECONDARY_PORTRAIT_PALETTE,
      });
    }
    const drawPrimaryGlasses = () => {
      drawBlurredPlane(ctx, w, h, glassBlur, (c) => {
        const fx = t[20] * w;
        const fy = t[21] * h;
        const fw = t[22] * w;
        const fh = t[23] * h;
        const fcx = fx + 0.5 * fw;
        const ry = fh * 0.48;
        const rx = clamp(fw * 0.5, ry * 0.68, ry * 0.84);
        const ey = fy + fh * 0.45;
        const lx = fcx - rx * 0.36;
        const rxx = fcx + rx * 0.36;
        const lr = Math.max(5, rx * 0.3);
        const lh = Math.max(4, lr * 0.72);
        c.strokeStyle = rgbCss(toneRgb(38, 34, 32, gain, night));
        c.lineWidth = Math.max(1.8, rx * 0.045);
        for (const gx of [lx, rxx]) {
          c.fillStyle = "rgba(220, 236, 248, 0.16)";
          c.beginPath();
          c.roundRect(gx - lr, ey - lh, lr * 2, lh * 2, lh * 0.65);
          c.fill();
          c.stroke();
          c.save();
          c.strokeStyle = "rgba(255, 255, 255, 0.48)";
          c.lineWidth = Math.max(1.2, rx * 0.028);
          c.beginPath();
          c.moveTo(gx - lr * 0.55, ey - lh * 0.55);
          c.lineTo(gx - lr * 0.05, ey + lh * 0.45);
          c.stroke();
          c.restore();
        }
        c.beginPath();
        c.moveTo(lx + lr, ey - lh * 0.12);
        c.quadraticCurveTo(fcx, ey - lh * 0.45, rxx - lr, ey - lh * 0.12);
        c.stroke();
      });
    };
    people.sort((p, q) => q.dist - p.dist);
    for (const p of people) {
      drawPortraitFigure(p.face, p.torso, p.headBlur, p.torsoBlur, p.pal);
      if (p.pal !== SECONDARY_PORTRAIT_PALETTE && (obsBits & 1) !== 0) {
        drawPrimaryGlasses();
      }
    }

    // 4. Near-foreground café bistro table & ceramic espresso cup (fgBlur).
    const fg = foregroundRect(kind, panX, panY, false);
    if (fg) {
      drawBlurredPlane(ctx, w, h, fgBlur, (c) => {
        const rx = fg[0] * w;
        const ry = fg[1] * h;
        const rw = (fg[2] - fg[0]) * w;
        const rh = (fg[3] - fg[1]) * h;
        const ty0 = ry + rh * 0.44;
        c.fillStyle = rgbCss(toneRgb(166, 134, 100, gain, night));
        c.beginPath();
        c.roundRect(rx, ty0, rw, rh * 0.64, Math.max(4, rw * 0.06));
        c.fill();
        c.fillStyle = rgbCss(toneRgb(118, 88, 60, gain, night));
        c.fillRect(rx, ty0 + rh * 0.12, rw, Math.max(2, rh * 0.05));

        const cx = rx + rw * 0.5;
        const cupW = rw * 0.34;
        const cupH = rh * 0.42;
        const cupY = ry + rh * 0.08;
        c.fillStyle = rgbCss(toneRgb(226, 220, 208, gain, night));
        c.beginPath();
        c.ellipse(cx, ty0 + rh * 0.03, cupW * 0.82, Math.max(3, rh * 0.08), 0, 0, Math.PI * 2);
        c.fill();
        c.fillStyle = rgbCss(toneRgb(240, 234, 222, gain, night));
        c.beginPath();
        c.roundRect(cx - cupW * 0.5, cupY, cupW, cupH, [2, 2, cupW * 0.32, cupW * 0.32]);
        c.fill();
        c.strokeStyle = rgbCss(toneRgb(232, 225, 212, gain, night));
        c.lineWidth = Math.max(2, cupW * 0.1);
        c.beginPath();
        c.arc(cx + cupW * 0.5, cupY + cupH * 0.46, cupW * 0.2, -Math.PI * 0.45, Math.PI * 0.45);
        c.stroke();
        c.fillStyle = rgbCss(toneRgb(62, 42, 30, gain, night));
        c.beginPath();
        c.ellipse(cx, cupY + 2, cupW * 0.44, Math.max(2, rh * 0.045), 0, 0, Math.PI * 2);
        c.fill();
      });
    }
  }

  // 5. Foreground obstacles — exact bitmask parity with scene.rs:
  //    1 = Glasses (drawn in subject depth order above), 2 = Chain Fence, 4 = Branches,
  //    8 = Window Glare, 16 = Passing Pole / Stone Pillar.
  if ((obsBits & 4) !== 0) {
    drawBlurredPlane(ctx, w, h, branchBlur, (c) => {
      const bx = panX * 1.15 * w;
      const by = panY * 1.15 * h;
      c.strokeStyle = rgbCss(toneRgb(54, 68, 46, gain, night));
      c.lineWidth = Math.max(3, w * 0.006);
      c.lineCap = "round";
      c.beginPath();
      c.moveTo(-20 + bx, h * 0.14 + by);
      c.quadraticCurveTo(w * 0.24 + bx, h * 0.24 + by, w * 0.46 + bx, h * 0.19 + by);
      c.moveTo(w + 20 + bx, h * 0.1 + by);
      c.quadraticCurveTo(w * 0.78 + bx, h * 0.22 + by, w * 0.58 + bx, h * 0.17 + by);
      c.stroke();
      c.fillStyle = rgbCss(toneRgb(66, 94, 56, gain, night));
      for (const [lx, ly, ang] of [
        [0.14, 0.19, 0.4],
        [0.24, 0.22, -0.3],
        [0.35, 0.21, 0.35],
        [0.43, 0.19, -0.2],
        [0.64, 0.18, 0.3],
        [0.74, 0.2, -0.4],
        [0.86, 0.16, 0.25],
      ]) {
        c.save();
        c.translate(lx * w + bx, ly * h + by);
        c.rotate(ang);
        c.beginPath();
        c.ellipse(0, 0, w * 0.028, h * 0.013, 0, 0, Math.PI * 2);
        c.fill();
        c.restore();
      }
    });
  }

  if ((obsBits & 2) !== 0) {
    drawBlurredPlane(ctx, w, h, fenceBlur, (c) => {
      const fxShift = panX * 1.35 * w;
      const fyShift = panY * 1.35 * h;
      const pitch = Math.max(26, w * 0.082);
      c.strokeStyle = rgbCss(toneRgb(186, 192, 198, gain, night), 0.78);
      c.lineWidth = Math.max(1.6, w * 0.003);
      c.beginPath();
      for (let x = -h - pitch; x < w + h + pitch; x += pitch) {
        const xs = x + (fxShift % pitch);
        c.moveTo(xs, -12 + (fyShift % pitch));
        c.lineTo(xs + h * 0.82, h + 12 + (fyShift % pitch));
        c.moveTo(xs + h * 0.82, -12 + (fyShift % pitch));
        c.lineTo(xs, h + 12 + (fyShift % pitch));
      }
      c.stroke();
    });
  }

  if ((obsBits & 8) !== 0) {
    drawBlurredPlane(ctx, w, h, glareBlur, (c) => {
      const gx = panX * 1.1 * w;
      const g = c.createLinearGradient(w * 0.34 + gx, 0, w * 0.62 + gx, h * 0.4);
      g.addColorStop(0, "rgba(255, 252, 240, 0)");
      g.addColorStop(
        0.45,
        `rgba(255, 250, 234, ${(0.42 * clamp(gain + 0.2, 0.3, 1)).toFixed(3)})`
      );
      g.addColorStop(
        0.58,
        `rgba(255, 253, 245, ${(0.56 * clamp(gain + 0.2, 0.3, 1)).toFixed(3)})`
      );
      g.addColorStop(1, "rgba(255, 252, 240, 0)");
      c.fillStyle = g;
      c.fillRect(0, 0, w, h);
    });
  }

  if ((obsBits & 16) !== 0 && t[29] > 0.001) {
    const px = t[28] * w;
    const phw = t[29] * w;
    if (px + phw > -20 && px - phw < w + 20) {
      drawBlurredPlane(ctx, w, h, poleBlur, (c) => {
        const pg = c.createLinearGradient(px - phw, 0, px + phw, 0);
        if (kind === 8) {
          // Architectural fluted colonnade stone pillar (exact parity with x=pole_x, half_w=pole_half_w).
          pg.addColorStop(0, rgbCss(toneRgb(66, 68, 72, gain, night)));
          pg.addColorStop(0.28, rgbCss(toneRgb(118, 118, 116, gain, night)));
          pg.addColorStop(0.68, rgbCss(toneRgb(96, 97, 98, gain, night)));
          pg.addColorStop(1, rgbCss(toneRgb(54, 56, 60, gain, night)));
          c.fillStyle = pg;
          c.fillRect(px - phw, -16, phw * 2, h + 32);
          c.strokeStyle = rgbCss(toneRgb(74, 75, 78, gain, night), 0.55);
          c.lineWidth = Math.max(1, w * 0.0018);
          for (const u of [-0.52, 0, 0.52]) {
            c.beginPath();
            c.moveTo(px + u * phw, -16);
            c.lineTo(px + u * phw, h + 32);
            c.stroke();
          }
        } else {
          pg.addColorStop(0, rgbCss(toneRgb(48, 52, 58, gain, night)));
          pg.addColorStop(0.35, rgbCss(toneRgb(92, 98, 106, gain, night)));
          pg.addColorStop(1, rgbCss(toneRgb(38, 42, 48, gain, night)));
          c.fillStyle = pg;
          c.fillRect(px - phw, -16, phw * 2, h + 32);
        }
      });
    }
  }

  // 6. Continuous bright-sun lift (ev > 13), low-light sensor grain (ev < 5.5), & optical vignette
  //    in viewport coordinates.
  activeSceneXf = null;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  if (ev > 13.0) {
    const lift = clamp((ev - 13.0) / 8.5, 0, 0.22);
    ctx.fillStyle = `rgba(255, 252, 244, ${lift.toFixed(3)})`;
    ctx.fillRect(0, 0, viewW, viewH);
  }
  if (ev < 5.5) {
    const noiseAlpha = clamp(((5.5 - ev) / 9.5) * 0.24, 0, 0.26);
    ctx.save();
    ctx.globalAlpha = noiseAlpha;
    const ox = (state.frameCount * 37) & 127;
    const oy = (state.frameCount * 53) & 127;
    const pat = ctx.createPattern(grainTile, "repeat");
    if (pat) {
      ctx.translate(-ox, -oy);
      ctx.fillStyle = pat;
      ctx.fillRect(ox, oy, viewW, viewH);
    }
    ctx.restore();
  }

  // Subtle natural optical vignette.
  const vig = ctx.createRadialGradient(
    viewW * 0.5,
    viewH * 0.5,
    Math.min(viewW, viewH) * 0.36,
    viewW * 0.5,
    viewH * 0.5,
    Math.max(viewW, viewH) * 0.76
  );
  vig.addColorStop(0, "rgba(0,0,0,0)");
  vig.addColorStop(1, "rgba(0,0,0,0.22)");
  ctx.fillStyle = vig;
  ctx.fillRect(0, 0, viewW, viewH);
}

// ---- Status badge palette & plain-English text ----
const TRACK_STATE_COASTING = 2; // TrackState: Searching=0, Locked=1, CoastingOccluded=2, Reframed=3

function badgeInfo(t, sOff) {
  const code = Math.round(t[sOff + 18]);
  const settleMs = t[sOff + 107];
  const trackState = Math.round(t[sOff + 49]);
  const flags = Math.round(t[39]);
  const afLocked = (flags & 32) !== 0;
  const ev = t[2];

  if (afLocked && code === 2) {
    return {
      word: "Locked",
      color: "#3ad084",
      dotClass: "dot-ok",
      stroke: "#34d07f",
      dashed: false,
      time: fmtMs(settleMs),
    };
  }
  if (trackState === TRACK_STATE_COASTING && (state.modeIdx === 3 || state.modeIdx === 1)) {
    return {
      word: "Holding",
      color: "#5fd3ff",
      dotClass: "dot-hold",
      stroke: "#5fd3ff",
      dashed: true,
      time: fmtMs(settleMs),
    };
  }
  switch (code) {
    case 0:
      return {
        word: "Ready",
        color: "#e6e2d8",
        dotClass: "dot-idle",
        stroke: "#f2efe8",
        dashed: false,
        time: "",
      };
    case 1:
      return {
        word: "Focusing",
        color: "#f2efe8",
        dotClass: "dot-active",
        stroke: "#ffffff",
        dashed: false,
        time: "",
      };
    case 2:
      return {
        word: "Sharp",
        color: "#3ad084",
        dotClass: "dot-ok",
        stroke: "#34d07f",
        dashed: false,
        time: fmtMs(settleMs),
      };
    case 3:
      return {
        word: "Missed",
        color: "#ff7268",
        dotClass: "dot-bad",
        stroke: "#ff6459",
        dashed: true,
        time: fmtMs(settleMs),
      };
    case 4:
      return {
        word: ev <= -3.2 ? "Too dark" : "No texture",
        color: "#f5b449",
        dotClass: "dot-warn",
        stroke: "#f5b449",
        dashed: true,
        time: "",
      };
    case 5:
      if ((flags & 16) !== 0 && state.modeIdx !== 2) {
        return {
          word: ev <= -3.2 ? "Too dark" : "No texture",
          color: "#f5b449",
          dotClass: "dot-warn",
          stroke: "#f5b449",
          dashed: true,
          time: "",
        };
      }
      return {
        word: "Snap",
        color: "#f5b449",
        dotClass: "dot-warn",
        stroke: "#f5b449",
        dashed: false,
        time: fmtMs(settleMs),
      };
    case 6:
      return {
        word: "Holding",
        color: "#5fd3ff",
        dotClass: "dot-hold",
        stroke: "#5fd3ff",
        dashed: true,
        time: fmtMs(settleMs),
      };
    default:
      return {
        word: "Ready",
        color: "#e6e2d8",
        dotClass: "dot-idle",
        stroke: "#f2efe8",
        dashed: false,
        time: "",
      };
  }
}

// ---- Collision-safe label placement (never covers face box, top pill, or canvas edges) ----
function rectsOverlap(a, b) {
  return a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1];
}

function drawSafeTag(
  ctx,
  w,
  h,
  dpr,
  anchorRect,
  faceRect,
  text,
  accentColor,
  clipRange = null
) {
  const ui = Math.max(1, dpr);
  const fontPx = cssFontPx(12, ui);
  const leftBound = clipRange ? clipRange[0] : 0;
  const rightBound = clipRange ? clipRange[1] : w;
  const availW = Math.max(40, rightBound - leftBound - Math.round(14 * ui));
  ctx.save();
  ctx.font = `600 ${fontPx}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
  const padX = Math.round(8 * ui);
  const bh = Math.round(24 * ui);
  let label = text;
  if (Math.ceil(ctx.measureText(label).width) + padX * 2 > availW) {
    label = label
      .replace(/^Subject kept /, "Kept ")
      .replace(/^Subject (\d+%) · Ignored (\d+%)$/, "Kept $1 · Cut $2")
      .replace(/ · (\d+%) match$/, " · $1");
  }
  const bw = Math.min(availW, Math.ceil(ctx.measureText(label).width) + padX * 2);
  if (Math.ceil(ctx.measureText(label).width) + padX * 2 > availW + 2) {
    ctx.restore();
    return;
  }
  const minX = leftBound + Math.round(7 * ui);
  const maxX = Math.max(minX, rightBound - Math.round(7 * ui) - bw);
  const minY = Math.round(44 * ui);
  const maxY = h - Math.round((isTrackingHudVisible() ? 72 : 52) * ui) - bh;

  const prefX = clamp(anchorRect[0], minX, maxX);
  const candidates = [
    [prefX, anchorRect[1] - bh - 6],
    [prefX, anchorRect[3] + 6],
    [anchorRect[2] + 6, clamp(anchorRect[1], minY, maxY)],
    [anchorRect[0] - bw - 6, clamp(anchorRect[1], minY, maxY)],
    [minX, maxY],
    [maxX, maxY],
  ];

  let chosen = [clamp(prefX, minX, maxX), clamp(maxY, minY, Math.max(minY, maxY))];
  for (const [cx, cy] of candidates) {
    if (cx < minX || cx > maxX || cy < minY || cy > maxY) continue;
    const box = [cx, cy, cx + bw, cy + bh];
    if (!faceRect || !rectsOverlap(box, faceRect)) {
      chosen = [cx, cy];
      break;
    }
  }

  ctx.fillStyle = "rgba(18, 17, 15, 0.86)";
  ctx.beginPath();
  ctx.roundRect(chosen[0], chosen[1], bw, bh, bh * 0.5);
  ctx.fill();
  ctx.strokeStyle = accentColor || "rgba(247, 245, 240, 0.45)";
  ctx.lineWidth = Math.max(1, dpr);
  ctx.stroke();

  ctx.fillStyle = "#f7f5f0";
  ctx.textBaseline = "middle";
  ctx.fillText(label, chosen[0] + padX, chosen[1] + bh * 0.5 + 0.5);
  ctx.restore();
}

// ---- Camera reticle (Leica / Ricoh corner brackets + tap target pin) ----
function drawCameraReticle(ctx, w, h, realDpr, t, sOff, binfo) {
  const dpr = Math.max(1, realDpr);
  const xf = stageTransform(w, h, Math.round(t[40]));
  const kindCode = Math.round(t[sOff + 50]);
  const useTrack = t[sOff + 42] > 0.015 && t[sOff + 43] > 0.015;
  let bx = xf.ox + (useTrack ? t[sOff + 40] : t[sOff + 36]) * xf.sw;
  let by = xf.oy + (useTrack ? t[sOff + 41] : t[sOff + 37]) * xf.sh;
  let bw = (useTrack ? t[sOff + 42] : t[sOff + 38]) * xf.sw;
  let bh = (useTrack ? t[sOff + 43] : t[sOff + 39]) * xf.sh;

  const minSide = Math.max(26, Math.round(30 * dpr));
  if (bw < minSide) {
    bx -= 0.5 * (minSide - bw);
    bw = minSide;
  }
  if (bh < minSide) {
    by -= 0.5 * (minSide - bh);
    bh = minSide;
  }
  // On portrait cover-crop viewports, if a tracked subject steps temporarily past the left/right
  // visible edge, draw a subtle edge-chevron cue at the subject's height instead of pinning a
  // detached green reticle onto the empty background wall.
  const rawCx = bx + 0.5 * bw;
  const rawCy = by + 0.5 * bh;
  if (rawCx < -4 * dpr || rawCx > w + 4 * dpr || rawCy < -4 * dpr || rawCy > h + 4 * dpr) {
    const onRight = rawCx > w * 0.5;
    const ex = onRight ? w - 10 * dpr : 10 * dpr;
    const ey = clamp(rawCy, 56 * dpr, h - 56 * dpr);
    const dir = onRight ? 1 : -1;
    const arm = 6 * dpr;
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "rgba(0, 0, 0, 0.55)";
    ctx.lineWidth = Math.max(3, 3.2 * dpr);
    ctx.beginPath();
    ctx.moveTo(ex - dir * arm, ey - arm);
    ctx.lineTo(ex, ey);
    ctx.lineTo(ex - dir * arm, ey + arm);
    ctx.stroke();
    ctx.strokeStyle = binfo.stroke;
    ctx.lineWidth = Math.max(1.8, 2 * dpr);
    ctx.stroke();
    ctx.restore();
    return;
  }
  bx = clamp(bx, 6, w - bw - 6);
  by = clamp(by, 6, h - bh - 6);

  if (!state.reducedMotion) {
    const age = performance.now() - state.tapPulseMs;
    if (age >= 0 && age < 180) {
      const k = 1 + 0.14 * (1 - age / 180);
      const cx = bx + 0.5 * bw;
      const cy = by + 0.5 * bh;
      bw *= k;
      bh *= k;
      bx = cx - 0.5 * bw;
      by = cy - 0.5 * bh;
    }
  }

  const corner = clamp(Math.min(bw, bh) * 0.26, 7 * dpr, 16 * dpr);

  ctx.save();
  if (binfo.dashed) {
    ctx.strokeStyle = "rgba(0, 0, 0, 0.55)";
    ctx.lineWidth = Math.max(2.6, 2.8 * dpr);
    ctx.setLineDash([5 * dpr, 4 * dpr]);
    ctx.strokeRect(bx, by, bw, bh);
    ctx.strokeStyle = binfo.stroke;
    ctx.lineWidth = Math.max(1.5, 1.7 * dpr);
    ctx.strokeRect(bx, by, bw, bh);
    ctx.setLineDash([]);
  } else {
    const strokeCorners = (color, lw) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.lineCap = "square";
      ctx.beginPath();
      ctx.moveTo(bx, by + corner);
      ctx.lineTo(bx, by);
      ctx.lineTo(bx + corner, by);
      ctx.moveTo(bx + bw - corner, by);
      ctx.lineTo(bx + bw, by);
      ctx.lineTo(bx + bw, by + corner);
      ctx.moveTo(bx + bw, by + bh - corner);
      ctx.lineTo(bx + bw, by + bh);
      ctx.lineTo(bx + bw - corner, by + bh);
      ctx.moveTo(bx + corner, by + bh);
      ctx.lineTo(bx, by + bh);
      ctx.lineTo(bx, by + bh - corner);
      ctx.stroke();
    };
    strokeCorners("rgba(0, 0, 0, 0.62)", Math.max(3.2, 3.4 * dpr));
    strokeCorners(binfo.stroke, Math.max(1.8, 2.0 * dpr));

    if (kindCode === 1 || kindCode === 2) {
      const cx = bx + 0.5 * bw;
      const cy = by + 0.5 * bh;
      const arm = Math.max(3, 3.5 * dpr);
      ctx.strokeStyle = binfo.stroke;
      ctx.lineWidth = Math.max(1.2, 1.3 * dpr);
      ctx.beginPath();
      ctx.moveTo(cx - arm, cy);
      ctx.lineTo(cx + arm, cy);
      ctx.moveTo(cx, cy - arm);
      ctx.lineTo(cx, cy + arm);
      ctx.stroke();
    }
  }

  if (t[42] > 0.5) {
    const tx = clamp(xf.ox + t[43] * xf.sw, 10 * dpr, w - 10 * dpr);
    const ty = clamp(xf.oy + t[44] * xf.sh, 10 * dpr, h - 10 * dpr);
    const pr = Math.max(5, 5.5 * dpr);
    ctx.strokeStyle = "rgba(0, 0, 0, 0.65)";
    ctx.lineWidth = Math.max(2.8, 3.0 * dpr);
    ctx.beginPath();
    ctx.arc(tx, ty, pr, 0, Math.PI * 2);
    ctx.stroke();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = Math.max(1.4, 1.6 * dpr);
    ctx.beginPath();
    ctx.arc(tx, ty, pr, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = binfo.stroke;
    ctx.beginPath();
    ctx.arc(tx, ty, Math.max(2, 2.2 * dpr), 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

// ---- 5 Mutually Exclusive Self-Explanatory Overlay Lenses ----
function drawActiveOverlay(ctx, sceneBuf, w, h, realDpr, t, sOff, side, clipRange = null) {
  if (state.overlay === "off") return;
  const dpr = Math.max(1, realDpr);
  const kind = Math.round(t[40]);
  const xf = stageTransform(w, h, kind);
  const custom = (Math.round(t[39]) & 64) !== 0;
  const faceRect =
    !custom && kind !== 7
      ? [
          xf.ox + t[20] * xf.sw,
          xf.oy + t[21] * xf.sh,
          xf.ox + (t[20] + t[22]) * xf.sw,
          xf.oy + (t[21] + t[23]) * xf.sh,
        ]
      : null;

  const rx = xf.ox + t[sOff + 36] * xf.sw;
  const ry = xf.oy + t[sOff + 37] * xf.sh;
  const rw = t[sOff + 38] * xf.sw;
  const rh = t[sOff + 39] * xf.sh;
  const roiRect = [rx, ry, rx + rw, ry + rh];

  if (state.overlay === "mask") {
    const masks = maskView();
    const subjOff = side === 0 ? 0 : 512;
    const obsOff = side === 0 ? 256 : 768;
    const cw = rw / 16;
    const ch = rh / 16;
    ctx.save();
    for (let r = 0; r < 16; r++) {
      for (let c = 0; c < 16; c++) {
        const i = r * 16 + c;
        const sw = masks[subjOff + i] / 255;
        const ow = masks[obsOff + i] / 255;
        const x = rx + c * cw;
        const y = ry + r * ch;
        if (ow > 0.62 && ow > sw * 1.15) {
          ctx.fillStyle = `rgba(244, 92, 76, ${(0.16 + 0.36 * ow).toFixed(3)})`;
          ctx.fillRect(x, y, cw + 0.4, ch + 0.4);
          ctx.strokeStyle = `rgba(255, 214, 204, ${(0.52 * ow).toFixed(3)})`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(x, y + ch);
          ctx.lineTo(x + cw, y);
          ctx.stroke();
        } else if (sw > 0.2) {
          ctx.fillStyle = `rgba(46, 208, 126, ${(0.14 + 0.34 * sw).toFixed(3)})`;
          ctx.fillRect(x, y, cw + 0.4, ch + 0.4);
        }
      }
    }
    ctx.strokeStyle = "rgba(255, 255, 255, 0.72)";
    ctx.lineWidth = Math.max(1.2, dpr);
    ctx.strokeRect(rx, ry, rw, rh);
    ctx.restore();

    const kept = Math.round(clamp(t[sOff + 58], 0, 1) * 100);
    const ign = Math.round(clamp(t[sOff + 59], 0, 1) * 100);
    const summary = ign > 1 ? `Subject ${kept}% · Ignored ${ign}%` : `Subject kept ${kept}%`;
    drawSafeTag(ctx, w, h, dpr, roiRect, faceRect, summary, "#3ad084", clipRange);
    return;
  }

  if (state.overlay === "tracker") {
    ctx.save();
    if (t[sOff + 46] > 0.02 && t[sOff + 47] > 0.02 && t[sOff + 46] < 0.84 && t[sOff + 47] < 0.88) {
      const px = xf.ox + t[sOff + 44] * xf.sw;
      const py = xf.oy + t[sOff + 45] * xf.sh;
      const pw = t[sOff + 46] * xf.sw;
      const ph = t[sOff + 47] * xf.sh;
      ctx.strokeStyle = "rgba(125, 184, 255, 0.85)";
      ctx.lineWidth = Math.max(1.4, 1.5 * dpr);
      ctx.setLineDash([6 * dpr, 4 * dpr]);
      ctx.strokeRect(px, py, pw, ph);
      ctx.setLineDash([]);
    }
    ctx.strokeStyle = "rgba(255, 255, 255, 0.55)";
    ctx.lineWidth = Math.max(1.1, dpr);
    ctx.strokeRect(rx, ry, rw, rh);

    const vx = t[sOff + 53];
    const vy = t[sOff + 54];
    if (Math.hypot(vx, vy) > 0.04) {
      const cx = xf.ox + (t[sOff + 40] + 0.5 * t[sOff + 42]) * xf.sw;
      const cy = xf.oy + (t[sOff + 41] + 0.5 * t[sOff + 43]) * xf.sh;
      const ex = clamp(cx + vx * xf.sw * 0.22, 14 * dpr, w - 14 * dpr);
      const ey = clamp(cy + vy * xf.sh * 0.22, 42 * dpr, h - 38 * dpr);
      ctx.strokeStyle = "#ffd166";
      ctx.lineWidth = Math.max(2, 2.2 * dpr);
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(ex, ey);
      ctx.stroke();
      const ang = Math.atan2(ey - cy, ex - cx);
      const head = 7 * dpr;
      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - head * Math.cos(ang - 0.5), ey - head * Math.sin(ang - 0.5));
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - head * Math.cos(ang + 0.5), ey - head * Math.sin(ang + 0.5));
      ctx.stroke();
    }
    ctx.restore();

    const tid = Math.round(t[sOff + 48]);
    const tkind = TARGET_NAMES[Math.round(t[sOff + 50])] || "Focus area";
    const conf = Math.round(clamp(t[sOff + 51], 0, 1) * 100);
    const label = tid > 0 ? `${tkind} #${tid} · ${conf}% match` : "Fixed focus area";
    drawSafeTag(ctx, w, h, dpr, roiRect, faceRect, label, "#7db8ff", clipRange);
    return;
  }

  if (state.overlay === "phase") {
    ctx.save();
    const pdPct = t[3];
    if (pdPct > 0.5 && t[6] > 0.01 && t[7] > 0.01) {
      const px = clamp(xf.ox + t[4] * xf.sw, 4 * dpr, w - 4 * dpr);
      const py = clamp(xf.oy + t[5] * xf.sh, 4 * dpr, h - 4 * dpr);
      const px1 = clamp(xf.ox + (t[4] + t[6]) * xf.sw, px, w - 4 * dpr);
      const py1 = clamp(xf.oy + (t[5] + t[7]) * xf.sh, py, h - 4 * dpr);
      const pw = px1 - px;
      const ph = py1 - py;
      ctx.strokeStyle = "rgba(255, 224, 138, 0.82)";
      ctx.lineWidth = Math.max(1.4, 1.5 * dpr);
      ctx.setLineDash([7 * dpr, 5 * dpr]);
      ctx.strokeRect(px, py, pw, ph);
      ctx.setLineDash([]);
    }

    for (let zr = 0; zr < 3; zr++) {
      for (let zc = 0; zc < 3; zc++) {
        const def = t[sOff + 95 + zr * 3 + zc];
        if (!Number.isFinite(def)) continue;
        const zx = rx + ((zc + 0.5) / 3) * rw;
        const zy = ry + ((zr + 0.5) / 3) * rh;
        const inTune = Math.abs(def) <= Math.max(10, t[35]);
        ctx.fillStyle = inTune ? "#3ad084" : def > 0 ? "#ffd166" : "#7db8ff";
        ctx.beginPath();
        ctx.arc(zx, zy, Math.max(2.6, 3.0 * dpr), 0, Math.PI * 2);
        ctx.fill();
      }
    }

    const anchors = Math.min(2, Math.round(t[sOff + 61]));
    const rcx = rx + 0.5 * rw;
    const rcy = ry + 0.5 * rh;
    for (let i = 0; i < anchors; i++) {
      const ax = xf.ox + t[sOff + 62 + i * 3] * xf.sw;
      const ay = xf.oy + t[sOff + 63 + i * 3] * xf.sh;
      ctx.strokeStyle = "#ffd166";
      ctx.lineWidth = Math.max(2, 2.2 * dpr);
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.quadraticCurveTo(0.5 * (ax + rcx), Math.min(ay, rcy) - 24 * dpr, rcx, rcy);
      ctx.stroke();
      ctx.fillStyle = "#ffd166";
      ctx.beginPath();
      ctx.arc(ax, ay, Math.max(4, 4.5 * dpr), 0, Math.PI * 2);
      ctx.fill();
    }

    const zShift = t[sOff + 20];
    const zLim = t[sOff + 21];
    const xyMag = Math.hypot(t[sOff + 22], t[sOff + 23]);
    const activeShift = Math.round(t[sOff + 26]);
    const gw = Math.min(w - Math.round(20 * dpr), Math.round(212 * dpr));
    const gh = Math.round(44 * dpr);
    const gx = Math.round(10 * dpr);
    const hudBottomPad =
      dom.shell.dataset.trackHud === "on"
        ? window.innerWidth <= 900
          ? 80
          : 62
        : window.innerWidth <= 640
          ? 64
          : 52;
    const gy = h - gh - Math.round(hudBottomPad * dpr);
    ctx.fillStyle = "rgba(18, 17, 15, 0.86)";
    ctx.beginPath();
    ctx.roundRect(gx, gy, gw, gh, 8 * dpr);
    ctx.fill();
    ctx.strokeStyle = "rgba(255, 209, 102, 0.55)";
    ctx.lineWidth = 1;
    ctx.stroke();

    const fontPx = cssFontPx(12, dpr);
    ctx.font = `600 ${fontPx}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
    ctx.fillStyle = "#f7f5f0";
    let shiftLine =
      pdPct < 0.5 ? "Contrast only · Shift off" : "Sensor shift: off";
    if (activeShift === 1) {
      shiftLine = `Shake cancel ${xyMag.toFixed(0)} µm`;
    } else if (activeShift >= 2) {
      const zr = Math.round(zShift) || 0;
      shiftLine = `Depth shift ${zr > 0 ? "+" : ""}${zr} / ±${Math.round(zLim)} µm`;
    }
    ctx.fillText(shiftLine, gx + 9 * dpr, gy + 16 * dpr);

    const bx = gx + 9 * dpr;
    const by = gy + 26 * dpr;
    const bw = gw - 18 * dpr;
    const bh = Math.max(5, 6 * dpr);
    ctx.fillStyle = "rgba(255, 255, 255, 0.16)";
    ctx.beginPath();
    ctx.roundRect(bx, by, bw, bh, bh * 0.5);
    ctx.fill();
    const mid = bx + bw * 0.5;
    if (zLim > 0.5) {
      const frac = clamp(zShift / zLim, -1, 1);
      const fillW = Math.abs(frac) * bw * 0.48;
      ctx.fillStyle = "#ffd166";
      ctx.fillRect(frac >= 0 ? mid : mid - fillW, by, Math.max(2, fillW), bh);
    } else if (activeShift === 1 && t[sOff + 24] > 0.5) {
      const frac = clamp(xyMag / Math.min(200, t[sOff + 24]), 0, 1);
      ctx.fillStyle = "#5fd3ff";
      ctx.fillRect(bx, by, Math.max(2, frac * bw), bh);
    }
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(mid - 0.75, by - 1, 1.5, bh + 2);
    ctx.restore();
    return;
  }

  if (state.overlay === "peaking") {
    const pw = peakBuf.width;
    const ph = peakBuf.height;
    peakCtx.drawImage(sceneBuf, 0, 0, pw, ph);
    const src = peakCtx.getImageData(0, 0, pw, ph).data;
    const dst = peakImg.data;
    dst.fill(0);
    const ev = t[2];
    const thresh = ev < 1 ? 58 : 76;
    for (let y = 2; y < ph - 2; y++) {
      const row = y * pw;
      for (let x = 2; x < pw - 2; x++) {
        const idx = row + x;
        const iL = (idx - 1) * 4;
        const iR = (idx + 1) * 4;
        const iU = (idx - pw) * 4;
        const iD = (idx + pw) * 4;
        const lL = src[iL] * 0.3 + src[iL + 1] * 0.59 + src[iL + 2] * 0.11;
        const lR = src[iR] * 0.3 + src[iR + 1] * 0.59 + src[iR + 2] * 0.11;
        const lU = src[iU] * 0.3 + src[iU + 1] * 0.59 + src[iU + 2] * 0.11;
        const lD = src[iD] * 0.3 + src[iD + 1] * 0.59 + src[iD + 2] * 0.11;
        const grad = Math.abs(lR - lL) + Math.abs(lD - lU);
        if (grad >= thresh) {
          const o = idx * 4;
          dst[o] = 56;
          dst[o + 1] = 246;
          dst[o + 2] = 224;
          dst[o + 3] = clamp(Math.round((grad - thresh) * 3.4 + 120), 0, 245);
        }
      }
    }
    peakOutCtx.putImageData(peakImg, 0, 0);
    ctx.save();
    ctx.drawImage(peakOut, 0, 0, w, h);
    ctx.restore();
    return;
  }

  if (state.overlay === "curve") {
    const cam = currentCam();
    const fMm = Math.max(4, cam.focalMm || 18.3);
    const zToDist = (zUm) => {
      if (!Number.isFinite(zUm) || zUm <= 1.5) return 40;
      return clamp((fMm * fMm) / zUm + fMm * 1e-3, 0.12, 40);
    };
    const dMin = 0.15;
    const dMax = 40;
    const logSpan = Math.log(dMax / dMin);
    const dToU = (d) => clamp(Math.log(clamp(d, dMin, dMax) / dMin) / logSpan, 0, 1);

    const cw = Math.min(w - Math.round(20 * dpr), Math.round(236 * dpr));
    const ch = Math.round(96 * dpr);
    const cx = w - cw - Math.round(10 * dpr);
    const hudLift = isTrackingHudVisible() ? 74 : 52;
    const cy = h - ch - Math.round(hudLift * dpr);
    const px0 = cx + 12 * dpr;
    const pw = cw - 24 * dpr;
    const py0 = cy + 14 * dpr;
    const ph = ch - 34 * dpr;

    ctx.save();
    ctx.fillStyle = "rgba(18, 17, 15, 0.88)";
    ctx.beginPath();
    ctx.roundRect(cx, cy, cw, ch, 10 * dpr);
    ctx.fill();
    ctx.strokeStyle = "rgba(247, 245, 240, 0.38)";
    ctx.lineWidth = 1;
    ctx.stroke();

    const uNear = dToU(t[sOff + 15]);
    const uFar = dToU(Math.min(dMax, t[sOff + 16]));
    ctx.fillStyle = "rgba(58, 208, 132, 0.2)";
    ctx.fillRect(px0 + uNear * pw, py0, Math.max(2, (uFar - uNear) * pw), ph);

    const centerZ = t[sOff + 80] > 0.5 ? t[sOff + 80] : t[sOff + 1];
    const sigZ = Math.max(22, t[sOff + 81] > 4 ? t[sOff + 81] * 1.6 : t[36] * 1.8);
    const secMass = clamp(t[sOff + 82], 0, 0.85);
    // Subtle translucent area fill under the focus curve + crisp stroke.
    const curvePts = [];
    const N = 64;
    for (let i = 0; i <= N; i++) {
      const u = i / N;
      const d = dMin * Math.exp(u * logSpan);
      const z = (fMm * fMm) / Math.max(0.02, d - fMm * 1e-3);
      let val = Math.exp(-0.5 * Math.pow((z - centerZ) / sigZ, 2));
      if (secMass > 0.05 && t[sOff + 89] > 0.5) {
        val = Math.max(
          val,
          secMass * Math.exp(-0.5 * Math.pow((z - t[sOff + 89]) / (sigZ * 1.05), 2))
        );
      }
      curvePts.push([px0 + u * pw, py0 + ph - clamp(val, 0, 1) * (ph - 5)]);
    }
    ctx.fillStyle = side === 1 ? "rgba(109, 166, 255, 0.22)" : "rgba(216, 211, 201, 0.18)";
    ctx.beginPath();
    ctx.moveTo(px0, py0 + ph);
    for (const [gx, gy] of curvePts) ctx.lineTo(gx, gy);
    ctx.lineTo(px0 + pw, py0 + ph);
    ctx.closePath();
    ctx.fill();

    ctx.strokeStyle = side === 1 ? "#7db4ff" : "#e2ddd3";
    ctx.lineWidth = Math.max(1.8, 2.0 * dpr);
    ctx.beginPath();
    curvePts.forEach(([gx, gy], i) => (i === 0 ? ctx.moveTo(gx, gy) : ctx.lineTo(gx, gy)));
    ctx.stroke();

    const pts = readCurve(side);
    if (pts.length > 0) {
      let maxFv = 1e-3;
      for (const p of pts) if (p[1] > maxFv) maxFv = p[1];
      ctx.fillStyle = "#ffd166";
      for (const [z, fv] of pts) {
        const u = dToU(zToDist(z));
        const gy = py0 + ph - clamp(fv / maxFv, 0, 1) * (ph - 6);
        ctx.beginPath();
        ctx.arc(px0 + u * pw, gy, Math.max(2.2, 2.5 * dpr), 0, Math.PI * 2);
        ctx.fill();
      }
    }

    const uFoc = dToU(t[sOff]);
    ctx.strokeStyle = "#3ad084";
    ctx.lineWidth = Math.max(1.6, 1.8 * dpr);
    ctx.beginPath();
    ctx.moveTo(px0 + uFoc * pw, py0);
    ctx.lineTo(px0 + uFoc * pw, py0 + ph);
    ctx.stroke();

    ctx.strokeStyle = "rgba(255,255,255,0.28)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(px0, py0 + ph);
    ctx.lineTo(px0 + pw, py0 + ph);
    ctx.stroke();

    const tickPx = cssFontPx(12, dpr);
    ctx.font = `500 ${tickPx}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
    ctx.fillStyle = "rgba(247, 245, 240, 0.88)";
    ctx.textAlign = "center";
    for (const [d, lbl] of [
      [0.2, "0.2m"],
      [0.8, "0.8m"],
      [3.0, "3m"],
      [40, "∞"],
    ]) {
      ctx.fillText(lbl, px0 + dToU(d) * pw, py0 + ph + 14 * dpr);
    }
    ctx.restore();
  }
}

// ---- Semantic DOM outer-corner split-latency pill + live Viewfinder Tracking HUD ----
function formatCornerPillText(t, sOff, side, tier) {
  // tier: "full" (dual / wide single), "medium" (tablet split >= 600 px), "compact" (phone split < 600 px)
  const binfo = badgeInfo(t, sOff);
  const code = Math.round(t[sOff + 18]);
  const flags = Math.round(t[39]);
  const refused = code === 4 || (code === 5 && (flags & 16) !== 0 && state.modeIdx !== 2);
  const idMs = t[sOff + 106];
  const settleMs = t[sOff + 107];
  const hasId = Number.isFinite(idMs) && idMs > 0;
  const hasSettle = Number.isFinite(settleMs) && settleMs > 0;

  const sideLetter = side === 0 ? "A" : "B";
  const presetName = PRESET_SHORT[side === 0 ? state.presetA : state.presetB] || "Custom";
  const prefix = tier === "full" ? `${sideLetter} · ${presetName}` : sideLetter;

  if (refused) {
    return tier === "compact"
      ? `${prefix} · ${binfo.word} · —`
      : `${prefix} · ${binfo.word} · ID — · Settle —`;
  }
  if (code === 0 && !hasSettle) {
    if (hasId) {
      return tier === "compact"
        ? `${prefix} · ID ${fmtMsCompact(idMs, true)} · Ready`
        : `${prefix} · ID ${fmtMs(idMs)} · Ready`;
    }
    return `${prefix} · Ready · ${fmtDist(t[sOff])}`;
  }
  if (!hasSettle) {
    const liveWord = code === 1 ? "Focusing…" : code === 6 ? "Holding…" : "Settle —";
    if (hasId) {
      return tier === "compact"
        ? `${prefix} · ID ${fmtMsCompact(idMs, false)} · ${liveWord}`
        : `${prefix} · ID ${fmtMs(idMs)} · ${liveWord}`;
    }
    return `${prefix} · ID — · ${liveWord}`;
  }

  // Physical settle latched (`settle_ms >= id_ms` whenever `id_ms` is present).
  if (tier === "compact") {
    const idPart = hasId ? fmtMsCompact(idMs, false) : "—";
    const stPart = fmtMsCompact(settleMs, true);
    return `${prefix} · ID ${idPart} · Settle ${stPart}`;
  }
  const idPart = hasId ? fmtMs(idMs) : "—";
  const stPart = fmtMs(settleMs);
  const statusTag =
    binfo.word === "Missed" ? "Missed · " : binfo.word === "Snap" ? "Snap · " : "";
  return `${prefix} · ${statusTag}ID ${idPart} · Settle ${stPart}`;
}

function updateOneCornerPill(pillEl, dotEl, txtEl, t, sOff, side, tier, isSplitPair) {
  const binfo = badgeInfo(t, sOff);
  const dotCls = `vf-dot ${binfo.dotClass}`;
  if (dotEl.className !== dotCls) dotEl.className = dotCls;
  const text = formatCornerPillText(t, sOff, side, tier);
  if (txtEl.textContent !== text) txtEl.textContent = text;
  pillEl.classList.toggle("is-split-pair", isSplitPair);
}

function makeHudItem(key, val, toneClass) {
  const item = document.createElement("span");
  item.className = "vf-hud-item";
  const k = document.createElement("span");
  k.className = "vf-hud-k";
  k.textContent = key;
  const v = document.createElement("span");
  v.className = toneClass ? `vf-hud-v ${toneClass}` : "vf-hud-v";
  v.textContent = val;
  item.append(k, v);
  return item;
}

function makeHudRow(items) {
  const row = document.createElement("div");
  row.className = "vf-hud-row";
  items.forEach((it, idx) => {
    if (idx > 0) {
      const sep = document.createElement("span");
      sep.className = "vf-hud-sep";
      sep.setAttribute("aria-hidden", "true");
      sep.textContent = "·";
      row.append(sep);
    }
    row.append(it);
  });
  return row;
}

function updateOneTrackingHud(hudEl, t, sOff, compact, isSplitPair) {
  const visN = Math.round(Math.max(0, t[sOff + 117] || 0));
  const held = t[sOff + 111];
  const sharp = t[sOff + 112];
  const drops = Math.round(Math.max(0, t[sOff + 113] || 0));
  const swaps = Math.round(Math.max(0, t[sOff + 114] || 0));
  const lastRelock = t[sOff + 109];
  const meanRelock = t[sOff + 110];
  const relockMs = Number.isFinite(lastRelock) && lastRelock > 0 ? lastRelock : meanRelock;
  const errCm = t[sOff + 115];

  const heldStr = visN > 0 && Number.isFinite(held) && held >= 0 ? `${Math.round(clamp(held, 0, 100))}%` : "—";
  const sharpStr = visN > 0 && Number.isFinite(sharp) && sharp >= 0 ? `${Math.round(clamp(sharp, 0, 100))}%` : "—";
  const relockStr = compact ? fmtMsCompact(relockMs, true) : fmtMs(relockMs);
  const errStr = fmtCm(errCm, compact);

  const heldTone =
    visN < 6
      ? ""
      : held >= 88
        ? "is-good"
        : held >= 62
          ? "is-warn"
          : "is-bad";
  const sharpTone =
    visN < 6
      ? ""
      : sharp >= 82
        ? "is-good"
        : sharp >= 50
          ? "is-warn"
          : "is-bad";
  const dropTone = drops === 0 ? "" : drops <= 2 ? "is-warn" : "is-bad";
  const swapTone = swaps === 0 ? "" : "is-bad";
  const relockTone =
    !Number.isFinite(relockMs) || relockMs <= 0
      ? ""
      : relockMs <= 180
        ? "is-good"
        : relockMs <= 500
          ? "is-warn"
          : "is-bad";
  const errTone =
    !Number.isFinite(errCm) || errCm < 0
      ? ""
      : errCm <= 25
        ? ""
        : errCm <= 65
          ? "is-warn"
          : "is-bad";

  const sig = `${compact ? 1 : 0}|${isSplitPair ? 1 : 0}|${heldStr}|${sharpStr}|${drops}|${swaps}|${relockStr}|${errStr}|${heldTone}|${sharpTone}`;
  hudEl.classList.toggle("is-split-pair", isSplitPair);
  if (hudEl.dataset.sig === sig) return;
  hudEl.dataset.sig = sig;

  if (compact) {
    hudEl.replaceChildren(
      makeHudRow([
        makeHudItem("Held", heldStr, heldTone),
        makeHudItem("Sharp", sharpStr, sharpTone),
      ]),
      makeHudRow([
        makeHudItem("Drops", String(drops), dropTone),
        makeHudItem("Swaps", String(swaps), swapTone),
      ]),
      makeHudRow([
        makeHudItem("Re-lock", relockStr, relockTone),
        makeHudItem("Err", errStr, errTone),
      ])
    );
  } else {
    hudEl.replaceChildren(
      makeHudRow([
        makeHudItem("Held", heldStr, heldTone),
        makeHudItem("Sharp", sharpStr, sharpTone),
        makeHudItem("Re-lock", relockStr, relockTone),
      ]),
      makeHudRow([
        makeHudItem("Drops", String(drops), dropTone),
        makeHudItem("Swaps", String(swaps), swapTone),
        makeHudItem("Err", errStr, errTone),
      ])
    );
  }
}

function syncViewfinderHuds(t) {
  const aOff = TELEM_GLOBAL;
  const bOff = TELEM_GLOBAL + TELEM_SYS;
  const showTrack = isTrackingHudVisible();
  const vw = window.innerWidth;
  dom.shell.dataset.trackHud = showTrack ? "on" : "off";

  if (state.viewMode === "dual") {
    const dualTier = vw >= 920 ? "full" : vw >= 600 ? "medium" : "compact";
    const dualCompact = vw < 600;
    dom.pillDualA.hidden = false;
    dom.pillDualB.hidden = false;
    updateOneCornerPill(dom.pillDualA, dom.dotDualA, dom.txtDualA, t, aOff, 0, dualTier, false);
    updateOneCornerPill(dom.pillDualB, dom.dotDualB, dom.txtDualB, t, bOff, 1, dualTier, false);
    dom.hudDualA.hidden = !showTrack;
    dom.hudDualB.hidden = !showTrack;
    if (showTrack) {
      updateOneTrackingHud(dom.hudDualA, t, aOff, dualCompact, false);
      updateOneTrackingHud(dom.hudDualB, t, bOff, dualCompact, false);
    }
    return;
  }

  if (state.viewMode === "single") {
    const showA = state.singleSide === "a";
    const singleTier = vw >= 540 ? "full" : "medium";
    const singleCompact = vw < 360;
    dom.pillSplitA.hidden = !showA;
    dom.pillSplitB.hidden = showA;
    dom.pillSplitB.classList.toggle("vf-pill-left", !showA);
    dom.pillSplitB.classList.toggle("vf-pill-right", showA);
    if (showA) {
      updateOneCornerPill(dom.pillSplitA, dom.dotSplitA, dom.txtSplitA, t, aOff, 0, singleTier, false);
    } else {
      updateOneCornerPill(dom.pillSplitB, dom.dotSplitB, dom.txtSplitB, t, bOff, 1, singleTier, false);
    }
    dom.hudSplitA.hidden = !(showTrack && showA);
    dom.hudSplitB.hidden = !(showTrack && !showA);
    dom.hudSplitB.classList.toggle("vf-hud-left", !showA);
    dom.hudSplitB.classList.toggle("vf-hud-right", showA);
    if (showTrack) {
      if (showA) updateOneTrackingHud(dom.hudSplitA, t, aOff, singleCompact, false);
      else updateOneTrackingHud(dom.hudSplitB, t, bOff, singleCompact, false);
    }
    return;
  }

  // Interactive Split-Curtain mode (tablet & phone default).
  const splitTier = vw >= 880 ? "full" : vw >= 600 ? "medium" : "compact";
  const splitCompact = vw < 640;
  dom.pillSplitA.hidden = false;
  dom.pillSplitB.hidden = false;
  dom.pillSplitB.classList.remove("vf-pill-left");
  dom.pillSplitB.classList.add("vf-pill-right");
  updateOneCornerPill(dom.pillSplitA, dom.dotSplitA, dom.txtSplitA, t, aOff, 0, splitTier, true);
  updateOneCornerPill(dom.pillSplitB, dom.dotSplitB, dom.txtSplitB, t, bOff, 1, splitTier, true);

  dom.hudSplitA.hidden = !showTrack;
  dom.hudSplitB.hidden = !showTrack;
  dom.hudSplitB.classList.remove("vf-hud-left");
  dom.hudSplitB.classList.add("vf-hud-right");
  if (showTrack) {
    updateOneTrackingHud(dom.hudSplitA, t, aOff, splitCompact, true);
    updateOneTrackingHud(dom.hudSplitB, t, bOff, splitCompact, true);
  }
}

// ---- Uniform isotropic canvas backing-store sizing & dual/split/single compositor ----
function syncCanvasSize(canvas, maxDim = 1280) {
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(1, rect.width);
  const cssH = Math.max(1, rect.height);
  const rawDpr = Math.min(Math.max(1, window.devicePixelRatio || 1), 2);
  // Single uniform scale factor for both axes (dprX === dprY; zero anisotropic clamping).
  const scale = Math.min(rawDpr, maxDim / Math.max(cssW, cssH));
  const w = Math.max(2, Math.round(cssW * scale));
  const h = Math.max(2, Math.round(cssH * scale));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const dpr = w / cssW;
  return { w, h, cssW, cssH, dpr };
}

function renderOnePane(canvas, sceneBuf, t, sOff, side) {
  const { w, h, dpr } = syncCanvasSize(canvas);
  renderOpticalScene(sceneBuf, w, h, t, sOff);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.drawImage(sceneBuf, 0, 0);
  drawActiveOverlay(ctx, sceneBuf, w, h, dpr, t, sOff, side);
  drawCameraReticle(ctx, w, h, dpr, t, sOff, badgeInfo(t, sOff));
}

function renderSplitCanvas(canvas, t) {
  const { w, h, dpr } = syncCanvasSize(canvas);
  const aOff = TELEM_GLOBAL;
  const bOff = TELEM_GLOBAL + TELEM_SYS;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(1, 0, 0, 1, 0, 0);

  if (state.viewMode === "single") {
    const side = state.singleSide === "a" ? 0 : 1;
    const sOff = side === 0 ? aOff : bOff;
    const buf = side === 0 ? sceneBufA : sceneBufB;
    renderOpticalScene(buf, w, h, t, sOff);
    ctx.drawImage(buf, 0, 0);
    drawActiveOverlay(ctx, buf, w, h, dpr, t, sOff, side);
    drawCameraReticle(ctx, w, h, dpr, t, sOff, badgeInfo(t, sOff));
    return;
  }

  renderOpticalScene(sceneBufA, w, h, t, aOff);
  renderOpticalScene(sceneBufB, w, h, t, bOff);
  const splitX = Math.round(clamp(state.splitRatio, 0.1, 0.9) * w);

  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, splitX, h);
  ctx.clip();
  ctx.drawImage(sceneBufA, 0, 0);
  drawActiveOverlay(ctx, sceneBufA, w, h, dpr, t, aOff, 0, [0, splitX]);
  drawCameraReticle(ctx, w, h, dpr, t, aOff, badgeInfo(t, aOff));
  ctx.restore();

  ctx.save();
  ctx.beginPath();
  ctx.rect(splitX, 0, w - splitX, h);
  ctx.clip();
  ctx.drawImage(sceneBufB, 0, 0);
  drawActiveOverlay(ctx, sceneBufB, w, h, dpr, t, bOff, 1, [splitX, w]);
  drawCameraReticle(ctx, w, h, dpr, t, bOff, badgeInfo(t, bOff));
  ctx.restore();

  // Split curtain line + 48 px tactile handle.
  const handleY = Math.round(h * 0.54);
  const handleR = Math.round(24 * dpr);
  ctx.save();
  ctx.strokeStyle = "rgba(0, 0, 0, 0.5)";
  ctx.lineWidth = Math.max(3, 3 * dpr);
  ctx.beginPath();
  ctx.moveTo(splitX, 0);
  ctx.lineTo(splitX, h);
  ctx.stroke();

  ctx.strokeStyle = "rgba(255, 255, 255, 0.92)";
  ctx.lineWidth = Math.max(1.5, 1.6 * dpr);
  ctx.beginPath();
  ctx.moveTo(splitX, 0);
  ctx.lineTo(splitX, h);
  ctx.stroke();

  ctx.fillStyle = "rgba(22, 21, 19, 0.9)";
  ctx.beginPath();
  ctx.arc(splitX, handleY, handleR, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = Math.max(1.8, 1.8 * dpr);
  ctx.stroke();

  const ch = 5.5 * dpr;
  const off = 6 * dpr;
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = Math.max(1.8, 1.9 * dpr);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(splitX - off + ch * 0.5, handleY - ch);
  ctx.lineTo(splitX - off - ch * 0.5, handleY);
  ctx.lineTo(splitX - off + ch * 0.5, handleY + ch);
  ctx.moveTo(splitX + off - ch * 0.5, handleY - ch);
  ctx.lineTo(splitX + off + ch * 0.5, handleY);
  ctx.lineTo(splitX + off - ch * 0.5, handleY + ch);
  ctx.stroke();
  ctx.restore();
}

function renderViewfinders() {
  if (!state.wasm) return;
  const t = telemView();
  if (state.viewMode === "dual") {
    renderOnePane(dom.vfA, sceneBufA, t, TELEM_GLOBAL, 0);
    renderOnePane(dom.vfB, sceneBufB, t, TELEM_GLOBAL + TELEM_SYS, 1);
  } else {
    renderSplitCanvas(dom.vfSplit, t);
  }
  syncLiveReadouts(t);
  if (state.drawerOpen && state.activeTab === "inspect") {
    renderInspectTab(t);
  }
}

// ---- Sync concise top/bottom pill labels & live readouts ----
function syncLiveReadouts(t) {
  const cam = currentCam();
  const ap = t[1];
  const ev = t[2];
  const tapActive = t[42] > 0.5;
  const afLocked = (Math.round(t[39]) & 32) !== 0;
  const phone = window.innerWidth <= 600;

  dom.lblCamera.textContent = shortCameraTitle(cam, phone);
  dom.lblScene.textContent =
    state.customMediaKind === "photo"
      ? "Your Photo"
      : state.customMediaKind === "webcam"
        ? "Live Camera"
        : SCENES[state.sceneIdx].short;

  const modeWord = MODE_NAMES[state.modeIdx];
  const narrowPhone = window.innerWidth <= 430;
  dom.lblExposure.textContent = phone
    ? tapActive || afLocked || (narrowPhone && state.modeIdx === 1)
      ? fmtF(ap)
      : `${fmtF(ap)} · ${modeWord}`
    : `${fmtF(ap)} · ${lightWord(ev)} · ${modeWord}`;

  const ovShort = OVERLAY_META[state.overlay].short;
  const ovCompact =
    {
      off: "Overlay",
      mask: "Mask",
      tracker: "Tracker",
      phase: "Phase",
      peaking: "Peaking",
      curve: "Curve",
    }[state.overlay] || ovShort;
  dom.lblOverlay.textContent = phone
    ? narrowPhone
      ? ovCompact
      : state.overlay === "off"
        ? "Overlay"
        : ovShort
    : `Overlay: ${ovShort}`;

  dom.btnTracking.setAttribute("aria-pressed", String(state.modeIdx === 3));
  dom.btnAuto.hidden = !(tapActive || afLocked);
  syncViewfinderHuds(t);

  if (OVERLAY_META[state.overlay].legend) {
    dom.legend.textContent = OVERLAY_META[state.overlay].legend;
    dom.legend.hidden = false;
  } else {
    dom.legend.hidden = true;
  }

  const bOff = TELEM_GLOBAL + TELEM_SYS;
  const prov = Math.round(t[bOff + 27]);
  dom.lblShiftProv.textContent = SHIFT_PROV_NAMES[prov] || "Off";

  if (state.openPopover === "exposure") {
    const nearM = fmtDist(t[bOff + 15]);
    const farM = fmtDist(t[bOff + 16]);
    dom.valAperture.textContent = `${fmtF(ap)} · Sharp ${nearM}–${farM}`;
    dom.valLight.textContent = fmtSignedLight(ev);
    if (document.activeElement !== dom.dialLight) {
      dom.dialLight.value = String(Math.round(ev * 2) / 2);
    }
    if (document.activeElement !== dom.dialAperture) {
      dom.dialAperture.value = Math.log2(Math.max(1.0, ap)).toFixed(3);
    }
    for (const btn of dom.apertureStops.querySelectorAll("[data-fstop]")) {
      const fv = Number(btn.dataset.fstop);
      btn.setAttribute("aria-pressed", String(Math.abs(fv - ap) < 0.08));
    }
    for (const btn of dom.popExposure.querySelectorAll("[data-light]")) {
      const lv = btn.dataset.light;
      const active =
        lv === "scene"
          ? state.lightOverride === null
          : state.lightOverride !== null && Math.abs(Number(lv) - ev) < 0.35;
      btn.classList.toggle("is-active", active);
    }
  }
}

// ---- Plain-English Inspect tab ----
function describeWhy(t, sOff) {
  const binfo = badgeInfo(t, sOff);
  const focus = fmtDist(t[sOff]);
  const targetM = fmtDist(t[45]);
  const targetLayer = LAYER_NAMES[Math.round(t[46])] || "target";
  const rawSrc = SOURCE_NAMES[Math.round(t[sOff + 69])] || "optical focus";
  const targetCode = Math.round(t[sOff + 50]);
  const src =
    targetCode === 0 ? rawSrc.replace("subject-masked ", "unmasked zone ") : rawSrc;
  const tkind = TARGET_NAMES[targetCode] || "focus area";
  const ign = Math.round(clamp(t[sOff + 59], 0, 1) * 100);
  const idMs = t[sOff + 106];
  const settleMs = t[sOff + 107];
  const code = Math.round(t[sOff + 18]);
  const trackState = Math.round(t[sOff + 49]);

  if (trackState === TRACK_STATE_COASTING && (state.modeIdx === 3 || state.modeIdx === 1)) {
    return `Holding tracked trajectory at ${focus} across foreground occlusion (no identity swap).`;
  }
  if (code === 2) {
    const timeStr =
      idMs > 0 && settleMs > 0
        ? ` (ID ${fmtMs(idMs)}, settled in ${fmtMs(settleMs)})`
        : settleMs > 0
          ? ` (settled in ${fmtMs(settleMs)})`
          : "";
    const ignStr = ign >= 5 ? `, ignoring ${ign}% foreground clutter` : "";
    return `Locked sharply on ${tkind.toLowerCase()} at ${focus}${timeStr} using ${src}${ignStr}.`;
  }
  if (code === 3) {
    return `False green lock at ${focus} while the ${targetLayer} sits at ${targetM} (${fmtPct(t[sOff + 3])} sharp).`;
  }
  const unfocusable = (Math.round(t[39]) & 16) !== 0;
  if (code === 4 || (code === 5 && unfocusable && state.modeIdx !== 2)) {
    return t[2] <= -3.2
      ? `Honest refusal: scene is too dark to confirm sharp focus (held at ${focus}).`
      : `Honest refusal: surface lacks enough detail to confirm focus (no false green lock).`;
  }
  if (code === 5) {
    const stStr = settleMs > 0 ? ` in ${fmtMs(settleMs)}` : "";
    return `Snap focus settled at ${focus}${stStr} (${fmtPct(t[sOff + 3])} sharp on ${targetLayer}).`;
  }
  if (code === 6) {
    return `Holding subject trajectory at ${focus} across foreground occlusion.`;
  }
  if (code === 1) {
    const idStr = idMs > 0 ? ` (ID ${fmtMs(idMs)}, motor in transit)` : "";
    return `Focusing toward ${targetLayer}${idStr}, currently ${focus} via ${src}.`;
  }
  return `${binfo.word} at ${focus}. Hold the shutter or tap anywhere to focus.`;
}

function renderInspectTab(t) {
  const aOff = TELEM_GLOBAL;
  const bOff = TELEM_GLOBAL + TELEM_SYS;

  dom.whyA.textContent = describeWhy(t, aOff);
  dom.whyB.textContent = describeWhy(t, bOff);

  const wake = WAKE_NAMES[Math.round(t[bOff + 68])] || "Active";
  const rate = Math.round(Math.max(1, t[bOff + 78] || 60));
  const stackN = Math.round(t[bOff + 75]);
  dom.st1.textContent =
    stackN > 1 ? `${wake} · ${rate}/s · ${stackN}-frame stack` : `${wake} · ${rate} frames/s`;

  const tid = Math.round(t[bOff + 48]);
  const tkind = TARGET_NAMES[Math.round(t[bOff + 50])] || "Focus area";
  const grid = Math.round(t[bOff + 60]) || 16;
  const ign = Math.round(clamp(t[bOff + 59], 0, 1) * 100);
  dom.st2.textContent =
    tid > 0
      ? `${tkind} #${tid} · ${grid}×${grid} mask${ign > 1 ? ` (${ign}% ignored)` : ""}`
      : `Fixed area · ${grid}×${grid} grid`;

  const src = SOURCE_NAMES[Math.round(t[bOff + 69])] || "optical focus";
  const conf = Math.round(clamp(t[bOff + 72], 0, 100));
  dom.st3.textContent = `${src[0].toUpperCase()}${src.slice(1)} · ${conf}%`;

  const shiftMode = Math.round(t[bOff + 26]);
  const zRound = Math.round(t[bOff + 20]) || 0;
  dom.st4.textContent =
    shiftMode >= 2
      ? `Lens · ${zRound >= 0 ? "+" : "−"}${Math.abs(zRound)} µm sensor trim`
      : shiftMode === 1
        ? `Lens + ${Math.round(Math.hypot(t[bOff + 22], t[bOff + 23]))} µm shake cancel`
        : "Backlash-free lens drive";

  renderDofRuler(t, aOff, bOff);
  renderTimelineChart();
  const showTrack = isTrackingHudVisible();
  dom.inspectTrackBlock.hidden = !showTrack;
  if (showTrack) {
    renderTrackHealthChart(t, aOff, bOff);
  }

  const fmtShiftCell = (off) => {
    const m = Math.round(t[off + 26]);
    if (m >= 2) {
      const r = Math.round(t[off + 20]) || 0;
      return `${r > 0 ? "+" : ""}${r} µm`;
    }
    if (m === 1) return `${Math.round(Math.hypot(t[off + 22], t[off + 23]))} µm lateral`;
    return "0 µm";
  };

  const aId = t[aOff + 106];
  const bId = t[bOff + 106];
  const aSettle = t[aOff + 107];
  const bSettle = t[bOff + 107];
  const aReId = t[aOff + 108];
  const bReId = t[bOff + 108];
  const aReSettle = t[aOff + 109];
  const bReSettle = t[bOff + 109];
  const hasRecovery = aReId > 0 || bReId > 0 || aReSettle > 0 || bReSettle > 0;
  const fmtRecovery = (rid, rst) => {
    if (!(rid > 0) && !(rst > 0)) return "—";
    return `${fmtMs(rid)} / ${fmtMs(rst)}`;
  };

  const winLowerMs = (va, vb, tol, aMissed = true, bMissed = true) => {
    const ha = Number.isFinite(va) && va > 0;
    const hb = Number.isFinite(vb) && vb > 0;
    if (ha && hb) return vb + tol < va ? 1 : va + tol < vb ? -1 : 0;
    if (hb && !ha && aMissed) return 1;
    if (ha && !hb && bMissed) return -1;
    return 0;
  };

  const rows = [
    ["ID time", fmtMs(aId), fmtMs(bId), winLowerMs(aId, bId, 1)],
    ["Focus settle", fmtMs(aSettle), fmtMs(bSettle), winLowerMs(aSettle, bSettle, 2)],
    ["Optical & motor delta", fmtDeltaMs(aId, aSettle), fmtDeltaMs(bId, bSettle), 0],
  ];

  if (showTrack || hasRecovery) {
    const aHadDrop = Math.round(t[aOff + 113] || 0) > 0;
    const bHadDrop = Math.round(t[bOff + 113] || 0) > 0;
    rows.push([
      "Re-ID / Re-settle",
      fmtRecovery(aReId, aReSettle),
      fmtRecovery(bReId, bReSettle),
      winLowerMs(aReSettle, bReSettle, 5, aHadDrop, bHadDrop),
    ]);
  }

  if (showTrack) {
    const aHeld = t[aOff + 111];
    const bHeld = t[bOff + 111];
    const aSharpTrk = t[aOff + 112];
    const bSharpTrk = t[bOff + 112];
    const aDrops = Math.round(Math.max(0, t[aOff + 113] || 0));
    const bDrops = Math.round(Math.max(0, t[bOff + 113] || 0));
    const aSwaps = Math.round(Math.max(0, t[aOff + 114] || 0));
    const bSwaps = Math.round(Math.max(0, t[bOff + 114] || 0));
    const aMeanRelock = t[aOff + 110];
    const bMeanRelock = t[bOff + 110];
    const aErrLive = t[aOff + 115];
    const bErrLive = t[bOff + 115];
    const aErrAvg = t[aOff + 116];
    const bErrAvg = t[bOff + 116];
    rows.push(
      [
        "Target held",
        fmtPct(aHeld),
        fmtPct(bHeld),
        bHeld > aHeld + 1 ? 1 : aHeld > bHeld + 1 ? -1 : 0,
      ],
      [
        "Sharp while tracking",
        fmtPct(aSharpTrk),
        fmtPct(bSharpTrk),
        bSharpTrk > aSharpTrk + 1 ? 1 : aSharpTrk > bSharpTrk + 1 ? -1 : 0,
      ],
      [
        "Drops / swaps",
        `${aDrops} / ${aSwaps}`,
        `${bDrops} / ${bSwaps}`,
        bDrops + bSwaps < aDrops + aSwaps ? 1 : aDrops + aSwaps < bDrops + bSwaps ? -1 : 0,
      ],
      [
        "Mean re-lock time",
        fmtMs(aMeanRelock),
        fmtMs(bMeanRelock),
        winLowerMs(aMeanRelock, bMeanRelock, 5, aDrops > 0, bDrops > 0),
      ],
      [
        "Focus error (live / spread)",
        `${fmtCm(aErrLive)} / ${fmtCm(aErrAvg)}`,
        `${fmtCm(bErrLive)} / ${fmtCm(bErrAvg)}`,
        aErrAvg >= 0 && bErrAvg >= 0
          ? bErrAvg + 2 < aErrAvg
            ? 1
            : aErrAvg + 2 < bErrAvg
              ? -1
              : 0
          : 0,
      ]
    );
  }

  rows.push(
    ["Focused distance", fmtDist(t[aOff]), fmtDist(t[bOff]), 0],
    ["Target distance", fmtDist(t[45]), fmtDist(t[45]), 0],
    [
      "Target sharpness",
      fmtPct(t[aOff + 3]),
      fmtPct(t[bOff + 3]),
      t[bOff + 3] > t[aOff + 3] + 1 ? 1 : t[aOff + 3] > t[bOff + 3] + 1 ? -1 : 0,
    ],
    [
      "Blur circle",
      `${t[aOff + 4].toFixed(1)} µm`,
      `${t[bOff + 4].toFixed(1)} µm`,
      t[bOff + 4] + 0.5 < t[aOff + 4] ? 1 : t[aOff + 4] + 0.5 < t[bOff + 4] ? -1 : 0,
    ],
    [
      "Sharp depth zone",
      `${fmtDist(t[aOff + 15])}–${fmtDist(t[aOff + 16])}`,
      `${fmtDist(t[bOff + 15])}–${fmtDist(t[bOff + 16])}`,
      0,
    ],
    [
      "Visible hunting",
      (Math.round(t[aOff + 84]) & 2) !== 0 ? "Yes" : "None",
      (Math.round(t[bOff + 84]) & 2) !== 0 ? "Yes" : "None",
      0,
    ],
    ["Sensor shift", fmtShiftCell(aOff), fmtShiftCell(bOff), 0],
    ["Energy used", `${t[aOff + 33].toFixed(1)} mJ`, `${t[bOff + 33].toFixed(1)} mJ`, 0],
    ["Shots per charge", `${Math.round(t[aOff + 34])}`, `${Math.round(t[bOff + 34])}`, 0],
    [
      "Exposure & sensitivity",
      `${t[aOff + 77].toFixed(0)} ms · gain ${Math.round(t[aOff + 76] || 100)}`,
      `${t[bOff + 77].toFixed(0)} ms · gain ${Math.round(t[bOff + 76] || 100)}`,
      0,
    ],
    ["Safety issues", `${Math.round(t[aOff + 85])}`, `${Math.round(t[bOff + 85])}`, 0]
  );

  dom.inspectTbody.replaceChildren(
    ...rows.map(([name, va, vb, win]) => {
      const tr = document.createElement("tr");
      const td0 = document.createElement("td");
      td0.textContent = name;
      const td1 = document.createElement("td");
      td1.textContent = va;
      if (win < 0) td1.className = "is-win";
      const td2 = document.createElement("td");
      td2.textContent = vb;
      if (win > 0) td2.className = "is-win";
      tr.append(td0, td1, td2);
      return tr;
    })
  );
}

function chartPalette() {
  const dark = state.theme === "dark";
  return {
    bg: dark ? "#252420" : "#ebe8e1",
    ink: dark ? "#f3f1ec" : "#171614",
    muted: dark ? "#c2bdb3" : "#4a4741",
    grid: dark ? "rgba(255,255,255,0.14)" : "rgba(0,0,0,0.12)",
    a: dark ? "#b8b2a6" : "#6c675e",
    b: dark ? "#6da6ff" : "#1858c8",
    bBand: dark ? "rgba(109,166,255,0.28)" : "rgba(24,88,200,0.22)",
    aBand: dark ? "rgba(184,178,166,0.24)" : "rgba(108,103,94,0.2)",
    ok: dark ? "#3ad084" : "#0d7344",
    shift: dark ? "#f5b449" : "#9a5b00",
  };
}

function renderTrackHealthChart(t, aOff, bOff) {
  const c = dom.trackHealthCanvas;
  if (!c) return;
  const { w, h, dpr } = syncCanvasSize(c, 1024);
  const ctx = c.getContext("2d");
  const pal = chartPalette();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, w, h);

  const fontPx = cssFontPx(12, dpr);
  ctx.font = `600 ${fontPx}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
  ctx.textBaseline = "middle";

  const metrics = [
    ["Held", clamp(t[aOff + 111] || 0, 0, 100), clamp(t[bOff + 111] || 0, 0, 100)],
    ["Sharp", clamp(t[aOff + 112] || 0, 0, 100), clamp(t[bOff + 112] || 0, 0, 100)],
  ];
  const labelW = Math.round(52 * dpr);
  const rightW = Math.round(88 * dpr);
  const barX = labelW;
  const barW = Math.max(40, w - labelW - rightW);
  const barH = Math.max(6, Math.round(8 * dpr));

  metrics.forEach(([name, va, vb], idx) => {
    const cy = Math.round(h * (idx === 0 ? 0.3 : 0.72));
    ctx.fillStyle = pal.ink;
    ctx.textAlign = "left";
    ctx.fillText(name, Math.round(10 * dpr), cy);

    ctx.fillStyle = pal.grid;
    ctx.fillRect(barX, cy - barH - 1, barW, barH);
    ctx.fillRect(barX, cy + 2, barW, barH);

    ctx.fillStyle = pal.a;
    ctx.fillRect(barX, cy - barH - 1, Math.round((barW * va) / 100), barH);
    ctx.fillStyle = pal.b;
    ctx.fillRect(barX, cy + 2, Math.round((barW * vb) / 100), barH);

    ctx.fillStyle = pal.muted;
    ctx.textAlign = "right";
    ctx.fillText(
      `${Math.round(va)}% / ${Math.round(vb)}%`,
      w - Math.round(10 * dpr),
      cy
    );
  });

  const visN = Math.round(Math.max(0, t[bOff + 117] || 0));
  const bDrops = Math.round(Math.max(0, t[bOff + 113] || 0));
  const bSwaps = Math.round(Math.max(0, t[bOff + 114] || 0));
  const aSwaps = Math.round(Math.max(0, t[aOff + 114] || 0));
  const bRelock = fmtMs(t[bOff + 109] > 0 ? t[bOff + 109] : t[bOff + 110]);
  dom.trackHealthSummary.textContent =
    `Gray = A · Blue = B (${visN} frames) · B: ${bDrops} drops, ${bSwaps} swaps, re-lock ${bRelock} (A: ${aSwaps} swaps)`;
}

function renderDofRuler(t, aOff, bOff) {
  const c = dom.dofCanvas;
  const { w, h, dpr } = syncCanvasSize(c, 1024);
  if (w < 20 || h < 20) return;
  const ctx = c.getContext("2d");
  const pal = chartPalette();
  const dMin = 0.15;
  const dMax = 40;
  const span = Math.log(dMax / dMin);
  const xLeft = Math.round(30 * dpr);
  const xRight = w - Math.round(14 * dpr);
  const xOf = (d) =>
    xLeft + clamp(Math.log(clamp(d, dMin, dMax) / dMin) / span, 0, 1) * Math.max(10, xRight - xLeft);

  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, w, h);

  const yA = Math.round(h * 0.24);
  const yB = Math.round(h * 0.56);
  const bandH = Math.max(10, Math.round(12 * dpr));
  ctx.font = `600 ${cssFontPx(12.5, dpr)}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
  const drawTrack = (y, label, sOff, bandCol, lineCol) => {
    ctx.fillStyle = pal.muted;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(label, Math.round(8 * dpr), y);
    ctx.strokeStyle = pal.grid;
    ctx.lineWidth = Math.max(1, dpr);
    ctx.beginPath();
    ctx.moveTo(xLeft, y);
    ctx.lineTo(xRight, y);
    ctx.stroke();

    const x0 = xOf(t[sOff + 15]);
    const x1 = xOf(Math.min(dMax, t[sOff + 16]));
    ctx.fillStyle = bandCol;
    ctx.beginPath();
    ctx.roundRect(x0, y - bandH * 0.5, Math.max(3 * dpr, x1 - x0), bandH, 3 * dpr);
    ctx.fill();

    const xh = xOf(Math.min(dMax, t[sOff + 17]));
    ctx.strokeStyle = pal.muted;
    ctx.lineWidth = Math.max(1, dpr);
    ctx.beginPath();
    ctx.moveTo(xh, y - 4.5 * dpr);
    ctx.lineTo(xh, y + 4.5 * dpr);
    ctx.stroke();

    const xFocus = xOf(t[sOff]);
    ctx.strokeStyle = lineCol;
    ctx.lineWidth = Math.max(2, 2.2 * dpr);
    ctx.beginPath();
    ctx.moveTo(xFocus, y - 8 * dpr);
    ctx.lineTo(xFocus, y + 8 * dpr);
    ctx.stroke();
  };

  drawTrack(yA, "A", aOff, pal.aBand, pal.a);
  drawTrack(yB, "B", bOff, pal.bBand, pal.b);

  const xt = xOf(t[45]);
  const dr = Math.max(4, 4.5 * dpr);
  ctx.fillStyle = pal.ok;
  for (const y of [yA, yB]) {
    ctx.beginPath();
    ctx.moveTo(xt, y - dr);
    ctx.lineTo(xt + dr * 0.9, y);
    ctx.lineTo(xt, y + dr);
    ctx.lineTo(xt - dr * 0.9, y);
    ctx.closePath();
    ctx.fill();
  }

  ctx.font = `500 ${cssFontPx(12, dpr)}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
  ctx.fillStyle = pal.muted;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  for (const [d, lbl] of [
    [0.2, "0.2m"],
    [0.6, "0.6m"],
    [2.0, "2m"],
    [8.0, "8m"],
    [40, "∞"],
  ]) {
    ctx.fillText(lbl, xOf(d), h - Math.round(3 * dpr));
  }
}

function recordTimelineSample(t) {
  const aOff = TELEM_GLOBAL;
  const bOff = TELEM_GLOBAL + TELEM_SYS;
  state.timeline.push({
    target: clamp(t[45], 0.15, 40),
    a: clamp(t[aOff], 0.15, 40),
    b: clamp(t[bOff], 0.15, 40),
    shift: clamp(t[bOff + 20], -160, 160),
  });
  if (state.timeline.length > TIMELINE_CAP) state.timeline.shift();
}

function renderTimelineChart() {
  const c = dom.timelineCanvas;
  const { w, h, dpr } = syncCanvasSize(c, 1024);
  if (w < 20 || h < 20) return;
  const ctx = c.getContext("2d");
  const pal = chartPalette();
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, w, h);

  const pts = state.timeline;
  if (pts.length < 2) return;
  const x0 = Math.round(42 * dpr);
  const pw = Math.max(10, w - x0 - Math.round(10 * dpr));
  const y0 = Math.round(10 * dpr);
  const ph = Math.max(10, h - Math.round(20 * dpr));
  const dMin = 0.2;
  const dMax = 25;
  const span = Math.log(dMax / dMin);
  const yOf = (d) => y0 + ph - clamp(Math.log(clamp(d, dMin, dMax) / dMin) / span, 0, 1) * ph;

  ctx.strokeStyle = pal.grid;
  ctx.lineWidth = Math.max(1, dpr * 0.85);
  ctx.font = `500 ${cssFontPx(12, dpr)}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
  ctx.fillStyle = pal.muted;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const [d, lbl] of [
    [0.4, "0.4m"],
    [2.0, "2m"],
    [10, "10m"],
  ]) {
    const gy = yOf(d);
    ctx.beginPath();
    ctx.moveTo(x0, gy);
    ctx.lineTo(x0 + pw, gy);
    ctx.stroke();
    ctx.fillText(lbl, x0 - Math.round(6 * dpr), gy);
  }

  const plot = (key, color, lw, dash = []) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = lw * dpr;
    ctx.setLineDash(dash.map((v) => v * dpr));
    ctx.beginPath();
    for (let i = 0; i < pts.length; i++) {
      const gx = x0 + (i / (TIMELINE_CAP - 1)) * pw;
      const gy = yOf(pts[i][key]);
      if (i === 0) ctx.moveTo(gx, gy);
      else ctx.lineTo(gx, gy);
    }
    ctx.stroke();
    ctx.restore();
  };

  plot("target", pal.ok, 1.5, [5, 4]);
  plot("a", pal.a, 1.7);
  plot("b", pal.b, 2.1);

  ctx.strokeStyle = pal.shift;
  ctx.lineWidth = 1.4 * dpr;
  ctx.beginPath();
  for (let i = 0; i < pts.length; i++) {
    const gx = x0 + (i / (TIMELINE_CAP - 1)) * pw;
    const gy = y0 + ph - 10 * dpr - (pts[i].shift / 160) * 9 * dpr;
    if (i === 0) ctx.moveTo(gx, gy);
    else ctx.lineTo(gx, gy);
  }
  ctx.stroke();
}

// ---- Camera & Scene lists, popovers, drawer, and modals ----
function buildCameraList() {
  dom.camList.replaceChildren();
  const groups = new Map();
  for (const cam of state.cameras) {
    const v = cam.vendor || "Cameras";
    if (!groups.has(v)) groups.set(v, []);
    groups.get(v).push(cam);
  }
  let camGrpIdx = 0;
  for (const [vendor, list] of groups.entries()) {
    const groupEl = document.createElement("div");
    groupEl.className = "list-group";
    groupEl.setAttribute("role", "group");
    const headId = `cam-group-${camGrpIdx++}`;
    groupEl.setAttribute("aria-labelledby", headId);

    const heading = document.createElement("div");
    heading.className = "vendor-heading";
    heading.id = headId;
    heading.setAttribute("role", "presentation");
    heading.textContent = vendor;
    groupEl.append(heading);
    for (const cam of list) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cam-item";
      btn.setAttribute("role", "option");
      btn.dataset.camIdx = String(cam.index);
      btn.setAttribute("aria-selected", String(cam.index === state.cameraIdx));

      const top = document.createElement("div");
      top.className = "item-top";
      const nm = document.createElement("span");
      nm.className = "item-name";
      nm.textContent = displayCameraName(cam.name);
      const eq = document.createElement("span");
      eq.className = "item-badge";
      eq.textContent = `${Math.round(cam.equiv35Mm)} mm · ${fmtF(cam.minF)}`;
      top.append(nm, eq);

      const sub = document.createElement("span");
      sub.className = "item-sub";
      const stab = cam.hasIbis
        ? "Built-in sensor shift"
        : cam.hasOis
          ? "Fixed sensor · Lens stabilization"
          : "Fixed sensor";
      const vf = cam.hasEvf ? " · Viewfinder" : "";
      sub.textContent = `${displaySensorFormat(cam.sensorFormat)} · ${phaseDescription(cam)} · ${stab}${vf}`;

      btn.append(top, sub);
      btn.addEventListener("click", () => {
        selectCamera(cam.index);
        closePopovers();
      });
      groupEl.append(btn);
    }
    dom.camList.append(groupEl);
  }
}

function buildSceneList() {
  dom.sceneList.replaceChildren();
  let scGrpIdx = 0;
  for (const grp of SCENE_GROUPS) {
    const groupEl = document.createElement("div");
    groupEl.className = "list-group";
    groupEl.setAttribute("role", "group");
    const headId = `scene-group-${scGrpIdx++}`;
    groupEl.setAttribute("aria-labelledby", headId);

    const head = document.createElement("div");
    head.className = "vendor-heading";
    head.id = headId;
    head.setAttribute("role", "presentation");
    head.textContent = grp.heading;
    groupEl.append(head);

    for (const idx of grp.indices) {
      const sc = SCENES[idx];
      if (!sc) continue;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "scene-item";
      btn.setAttribute("role", "option");
      btn.dataset.sceneIdx = String(sc.idx);
      btn.setAttribute("aria-selected", String(sc.idx === state.sceneIdx));

      const nm = document.createElement("span");
      nm.className = "item-name";
      nm.textContent = sc.name;
      const sub = document.createElement("span");
      sub.className = "item-sub";
      sub.textContent = sc.desc;
      btn.append(nm, sub);
      btn.addEventListener("click", () => {
        selectScene(sc.idx);
        if (sc.idx !== 7) closePopovers();
      });
      groupEl.append(btn);
    }
    dom.sceneList.append(groupEl);
  }
}

function syncApertureDial() {
  const cam = currentCam();
  const minF = Math.max(1.0, cam.minF || 2.8);
  const maxF = Math.max(minF, cam.maxF || 16);
  dom.dialAperture.min = Math.log2(minF).toFixed(4);
  dom.dialAperture.max = Math.log2(maxF).toFixed(4);
  const curF = clamp(state.apertureOverride ?? minF, minF, maxF);
  dom.dialAperture.value = Math.log2(curF).toFixed(4);

  const stops = STANDARD_STOPS.filter((s) => s >= minF - 0.05 && s <= maxF + 0.05);
  if (!stops.some((s) => Math.abs(s - minF) < 0.12)) stops.unshift(minF);
  dom.apertureStops.replaceChildren(
    ...stops.map((f) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip-btn";
      btn.dataset.fstop = String(f);
      btn.textContent = fmtF(f);
      btn.setAttribute("aria-pressed", String(Math.abs(f - curF) < 0.08));
      btn.addEventListener("click", () => setApertureLive(f));
      return btn;
    })
  );
}

function syncSceneControls() {
  const t = telemView();
  state.obstacleBits = Math.round(t[30]);
  state.patternIdx = Math.round(t[41]);
  for (const el of dom.sceneList.querySelectorAll("[data-scene-idx]")) {
    el.setAttribute("aria-selected", String(Number(el.dataset.sceneIdx) === state.sceneIdx));
  }
  dom.patternBlock.hidden = state.sceneIdx !== 7 || state.customMediaKind !== null;
  for (const btn of dom.patternBlock.querySelectorAll("[data-pattern]")) {
    btn.setAttribute("aria-pressed", String(Number(btn.dataset.pattern) === state.patternIdx));
  }
  dom.chipObsPole.hidden = state.sceneIdx !== 4 && state.sceneIdx !== 8;
  dom.chipObsPole.textContent = state.sceneIdx === 8 ? "Stone Pillar" : "Passing Pole";
  for (const btn of dom.popScene.querySelectorAll("[data-obs]")) {
    const bit = Number(btn.dataset.obs);
    btn.setAttribute("aria-pressed", String((state.obstacleBits & bit) !== 0));
  }
  dom.btnClearMedia.hidden = state.customMediaKind === null;
}

function selectCamera(idx) {
  cancelBatchIfRunning();
  state.cameraIdx = clamp(idx, 0, Math.max(0, state.cameras.length - 1));
  state.apertureOverride = null;
  state.hwPhasePct = null;
  state.hwMotorScale = 1.0;
  state.hwShiftCap = 0;
  state.wasm.lab_set_camera(state.cameraIdx);
  const cam = currentCam();
  dom.hwPhase.value = String(Math.round(cam.phaseAreaPct));
  dom.valHwPhase.textContent = `Camera default (${Math.round(cam.phaseAreaPct)}%)`;
  dom.hwMotor.value = "1";
  dom.valHwMotor.textContent = "1.00× stock";
  dom.hwShiftCap.value = "0";
  for (const el of dom.camList.querySelectorAll("[data-cam-idx]")) {
    el.setAttribute("aria-selected", String(Number(el.dataset.camIdx) === state.cameraIdx));
  }
  syncApertureDial();
  state.timeline.length = 0;
  renderViewfinders();
}

function selectScene(idx, forcedMode = null) {
  cancelBatchIfRunning();
  stopCustomMedia(false);
  state.sceneIdx = clamp(idx, 0, SCENES.length - 1);
  state.lightOverride = null;
  state.panX = 0;
  state.panY = 0;
  state.wasm.lab_set_scene(state.sceneIdx);
  const sc = SCENES[state.sceneIdx];
  const nextMode =
    forcedMode !== null
      ? forcedMode
      : state.modeIdx === 3
        ? 3
        : sc?.dedicatedTracking
          ? 3
          : state.sceneIdx === 4
            ? 1
            : 0;
  if (state.modeIdx !== nextMode) {
    applyFocusMode(nextMode);
  }
  state.timeline.length = 0;
  syncSceneControls();
  renderViewfinders();
}

function setApertureLive(f) {
  const cam = currentCam();
  const clamped = clamp(f, cam.minF || 1.4, cam.maxF || 16);
  state.apertureOverride = clamped;
  state.wasm.lab_set_aperture_live(clamped);
  renderViewfinders();
}

function setLightOverride(evOrNull) {
  if (evOrNull === null) {
    state.lightOverride = null;
    state.wasm.lab_set_ev(0, 0);
  } else {
    const v = clamp(evOrNull, -4, 15);
    state.lightOverride = v;
    state.wasm.lab_set_ev(v, 1);
  }
  renderViewfinders();
}

function applyFocusMode(mode) {
  state.modeIdx = clamp(mode, 0, 3);
  state.wasm.lab_set_shooting_mode(state.modeIdx);
  for (const btn of dom.popExposure.querySelectorAll("[data-mode]")) {
    btn.setAttribute("aria-pressed", String(Number(btn.dataset.mode) === state.modeIdx));
  }
  dom.btnTracking.setAttribute("aria-pressed", String(state.modeIdx === 3));
}

function setFocusMode(mode) {
  const next = clamp(mode, 0, 3);
  if (next === 3) {
    if (!state.playing) setPlaying(true);
    if (!state.customMediaKind && !SCENES[state.sceneIdx]?.dynamic) {
      selectScene(FLAGSHIP_TRACKING_SCENE, 3);
      return;
    }
  }
  applyFocusMode(next);
  state.timeline.length = 0;
  renderViewfinders();
}

function toggleTrackingMode() {
  if (state.modeIdx === 3) {
    setFocusMode(0);
    showToast("Tracking off · Single focus");
  } else {
    setFocusMode(3);
    showToast(`Tracking · ${SCENES[state.sceneIdx].short}`);
  }
}

function setPlaying(playing) {
  state.playing = Boolean(playing);
  dom.btnPlay.textContent = state.playing ? "Pause" : "Play";
  dom.btnPlay.setAttribute("aria-pressed", String(state.playing));
  if (dom.btnExpPause) {
    dom.btnExpPause.textContent = state.playing ? "Pause" : "Resume";
    dom.btnExpPause.setAttribute("aria-pressed", String(!state.playing));
  }
}

function setMotionSpeed(speed) {
  const allowed = [0.25, 0.5, 1, 1.5];
  const picked = allowed.reduce((best, s) =>
    Math.abs(s - speed) < Math.abs(best - speed) ? s : best
  );
  state.motionSpeed = picked;
  for (const btn of document.querySelectorAll("[data-speed]")) {
    btn.setAttribute(
      "aria-pressed",
      String(Math.abs(Number(btn.dataset.speed) - picked) < 0.01)
    );
  }
}

function applyHardwareOverrides() {
  state.wasm.lab_set_hardware(
    state.apertureOverride ?? -1,
    state.hwPhasePct ?? -1,
    state.hwMotorScale,
    state.hwShiftCap
  );
  renderViewfinders();
}

function setOverlay(key) {
  if (!OVERLAY_META[key]) return;
  state.overlay = key;
  for (const btn of dom.popOverlay.querySelectorAll("[data-overlay]")) {
    btn.setAttribute("aria-checked", String(btn.dataset.overlay === key));
  }
  renderViewfinders();
}

function setViewMode(mode, byUser = true) {
  if (!["dual", "split", "single"].includes(mode)) return;
  state.viewMode = mode;
  if (byUser) state.userPickedView = true;
  dom.shell.dataset.view = mode;
  dom.dualGrid.hidden = mode !== "dual";
  dom.singleWrap.hidden = mode === "dual";
  dom.singleSideRow.hidden = mode !== "single";
  for (const btn of dom.drawer.querySelectorAll("[data-view-mode]")) {
    btn.setAttribute("aria-pressed", String(btn.dataset.viewMode === mode));
  }
  renderViewfinders();
}

function syncBTogglesFromPreset(presetIdx) {
  const row = PRESET_TOGGLES[presetIdx];
  if (!row) return;
  const [tracking, maskGrid, phase, cross, dfd, dark, stripe, shift] = row;
  const map = { 0: tracking, 2: phase, 3: cross, 4: dfd, 5: dark, 6: stripe };
  for (const cb of dom.drawer.querySelectorAll("[data-btog]")) {
    cb.checked = Boolean(map[Number(cb.dataset.btog)]);
  }
  dom.selMaskGrid.value = String(maskGrid);
  dom.selShiftMode.value = String(shift);
}

function setTheme(theme, persist = true) {
  state.theme = theme === "dark" ? "dark" : "light";
  document.documentElement.dataset.theme = state.theme;
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute("content", state.theme === "dark" ? "#121210" : "#f4f2ee");
  for (const btn of dom.drawer.querySelectorAll("[data-theme-pick]")) {
    btn.setAttribute("aria-pressed", String(btn.dataset.themePick === state.theme));
  }
  if (persist) {
    try {
      localStorage.setItem("af-lab-theme", state.theme);
    } catch {
      // Ignore unavailable storage.
    }
  }
  renderViewfinders();
}

function showToast(msg) {
  dom.toast.textContent = msg;
  dom.toast.hidden = false;
  clearTimeout(state.toastTimer);
  state.toastTimer = window.setTimeout(() => {
    dom.toast.hidden = true;
  }, 1700);
}

function clearTapToAuto(announce = true) {
  state.wasm.lab_set_af_lock(0);
  state.wasm.lab_tap_focus(-1, -1);
  if (announce) showToast("Automatic subject focus");
  renderViewfinders();
}

// ---- Popover, Drawer & Loupe management ----
const POP_MAP = {
  camera: [dom.popCamera, dom.btnCamera],
  scene: [dom.popScene, dom.btnScene],
  exposure: [dom.popExposure, dom.btnExposure],
  overlay: [dom.popOverlay, dom.btnOverlay],
};

function updateScrim() {
  const mobileDrawer = state.drawerOpen && window.innerWidth <= 1024;
  // Floating popovers use a transparent click-away scrim so live aperture, light, and overlay
  // changes remain 100% undimmed on the viewfinder while adjusting controls.
  dom.scrim.classList.toggle("is-clear", !mobileDrawer && Boolean(state.openPopover));
  dom.scrim.hidden = !(state.openPopover || mobileDrawer);
}

function closePopovers() {
  state.openPopover = null;
  for (const [pop, btn] of Object.values(POP_MAP)) {
    pop.hidden = true;
    btn.setAttribute("aria-expanded", "false");
  }
  updateScrim();
}

function togglePopover(name) {
  if (state.openPopover === name) {
    closePopovers();
    return;
  }
  if (state.drawerOpen && window.innerWidth <= 1024) {
    setDrawerOpen(false);
  }
  closePopovers();
  state.openPopover = name;
  const [pop, btn] = POP_MAP[name];
  pop.hidden = false;
  btn.setAttribute("aria-expanded", "true");
  if (name === "scene") syncSceneControls();
  if (name === "exposure") syncApertureDial();
  updateScrim();
  renderViewfinders();
}

function setDrawerOpen(open) {
  if (open) closePopovers();
  state.drawerOpen = Boolean(open);
  dom.drawer.hidden = !state.drawerOpen;
  dom.btnLab.setAttribute("aria-expanded", String(state.drawerOpen));
  updateScrim();
  if (state.drawerOpen) renderViewfinders();
}

function selectTab(tabName) {
  state.activeTab = tabName;
  for (const btn of dom.drawer.querySelectorAll("[data-tab]")) {
    const on = btn.dataset.tab === tabName;
    btn.setAttribute("aria-selected", String(on));
    const pane = $(`pane-${btn.dataset.tab}`);
    if (pane) pane.hidden = !on;
  }
  if (tabName === "inspect") renderInspectTab(telemView());
}

// ---- Tap-aware 1:1 Sharpness Loupe capture comparison ----
function openCaptureLoupe() {
  const t = telemView();
  const aOff = TELEM_GLOBAL;
  const bOff = TELEM_GLOBAL + TELEM_SYS;

  const rw = 960;
  const rh = 720;
  renderOpticalScene(sceneBufA, rw, rh, t, aOff);
  renderOpticalScene(sceneBufB, rw, rh, t, bOff);

  const tx = clamp(t[43], 0.08, 0.92);
  const ty = clamp(t[44], 0.08, 0.92);
  const cropW = Math.round(rw * 0.24);
  const cropH = Math.round(rh * 0.24);
  const sx = Math.round(clamp(tx * rw - cropW * 0.5, 0, rw - cropW));
  const sy = Math.round(clamp(ty * rh - cropH * 0.5, 0, rh - cropH));

  const drawCrop = (dst, src, sOff) => {
    const ctx = dst.getContext("2d");
    ctx.clearRect(0, 0, dst.width, dst.height);
    ctx.drawImage(src, sx, sy, cropW, cropH, 0, 0, dst.width, dst.height);
    const cx = clamp(((tx * rw - sx) / cropW) * dst.width, 16, dst.width - 16);
    const cy = clamp(((ty * rh - sy) / cropH) * dst.height, 16, dst.height - 16);
    const bi = badgeInfo(t, sOff);
    ctx.strokeStyle = "rgba(0,0,0,0.55)";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.arc(cx, cy, 14, 0, Math.PI * 2);
    ctx.stroke();
    ctx.strokeStyle = bi.stroke;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.arc(cx, cy, 14, 0, Math.PI * 2);
    ctx.stroke();
  };

  drawCrop(dom.loupeA, sceneBufA, aOff);
  drawCrop(dom.loupeB, sceneBufB, bOff);

  const biA = badgeInfo(t, aOff);
  const biB = badgeInfo(t, bOff);
  const nameA = PRESET_SHORT[state.presetA] || "System A";
  const nameB = PRESET_SHORT[state.presetB] || "System B";
  const latA = `ID ${fmtMs(t[aOff + 106])} · Settle ${fmtMs(t[aOff + 107])}`;
  const latB = `ID ${fmtMs(t[bOff + 106])} · Settle ${fmtMs(t[bOff + 107])}`;
  dom.loupeCapA.textContent = `A · ${nameA}: ${biA.word} · ${latA} · ${fmtDist(t[aOff])} (${fmtPct(t[aOff + 3])} sharp)`;
  dom.loupeCapB.textContent = `B · ${nameB}: ${biB.word} · ${latB} · ${fmtDist(t[bOff])} (${fmtPct(t[bOff + 3])} sharp)`;

  const tapped = t[42] > 0.5;
  const layer = LAYER_NAMES[Math.round(t[46])] || "target";
  dom.loupeSub.textContent = tapped
    ? `Magnified 1:1 crop at your tapped ${layer} (${fmtDist(t[45])}) at ${fmtF(t[1])}.`
    : `Magnified 1:1 crop at the ${layer} (${fmtDist(t[45])}) at ${fmtF(t[1])}.`;

  closePopovers();
  state.loupeOpen = true;
  dom.loupeModal.hidden = false;
  dom.btnLoupeDone.focus();
}

function closeCaptureLoupe() {
  state.loupeOpen = false;
  dom.loupeModal.hidden = true;
}

function triggerFullShutter() {
  if (!state.wasm) return;
  state.wasm.lab_full_press();
  dom.btnShutter.classList.add("is-full");
  if (!state.reducedMotion) {
    dom.flash.classList.add("is-active");
    window.setTimeout(() => dom.flash.classList.remove("is-active"), 90);
  }
  window.setTimeout(() => dom.btnShutter.classList.remove("is-full"), 160);
  renderViewfinders();
  openCaptureLoupe();
}

// ---- Viewfinder touch / mouse gesture controller ----
function attachViewfinderGestures(canvas, isSplitCanvas) {
  let g = null;

  const isNearSplitHandle = (rect, clientX, clientY) => {
    if (!isSplitCanvas || state.viewMode !== "split") return false;
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const sx = state.splitRatio * rect.width;
    const sy = rect.height * 0.54;
    return Math.hypot(x - sx, y - sy) <= SPLIT_GRAB_PX || (Math.abs(x - sx) <= 14 && y > 44);
  };

  canvas.addEventListener("pointermove", (e) => {
    if (!g) {
      if (isSplitCanvas) {
        const rect = canvas.getBoundingClientRect();
        canvas.classList.toggle("is-split-hover", isNearSplitHandle(rect, e.clientX, e.clientY));
      }
      return;
    }
    if (e.pointerId !== g.id) return;
    const rect = canvas.getBoundingClientRect();

    if (g.mode === "split") {
      state.splitRatio = clamp((e.clientX - rect.left) / Math.max(1, rect.width), 0.1, 0.9);
      canvas.setAttribute("aria-valuenow", String(Math.round(state.splitRatio * 100)));
      renderViewfinders();
      return;
    }

    const dx = e.clientX - g.startX;
    const dy = e.clientY - g.startY;
    if (g.mode === "pending" && Math.hypot(dx, dy) >= TAP_SLOP_PX) {
      clearTimeout(g.holdTimer);
      g.mode = "pan";
      canvas.classList.add("is-panning");
    }
    if (g.mode === "pan") {
      const xf = stageTransform(rect.width, rect.height, state.sceneIdx);
      state.panX = clamp(g.basePanX + dx / Math.max(120, xf.sw), -0.35, 0.35);
      state.panY = clamp(g.basePanY + dy / Math.max(120, xf.sh), -0.3, 0.3);
      state.wasm.lab_set_pan(state.panX, state.panY);
      renderViewfinders();
    }
  });

  canvas.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    if (state.openPopover) closePopovers();
    const rect = canvas.getBoundingClientRect();
    const mode = isNearSplitHandle(rect, e.clientX, e.clientY) ? "split" : "pending";
    try {
      canvas.setPointerCapture(e.pointerId);
    } catch {
      // Synthetic pointer events may omit active pointer capture.
    }
    const gesture = {
      id: e.pointerId,
      mode,
      startX: e.clientX,
      startY: e.clientY,
      basePanX: state.panX,
      basePanY: state.panY,
      holdTimer: 0,
    };
    if (mode === "pending") {
      gesture.holdTimer = window.setTimeout(() => {
        if (g === gesture && gesture.mode === "pending") {
          gesture.mode = "locked";
          state.wasm.lab_set_af_lock(1);
          showToast("Focus locked · tap Auto to release");
          renderViewfinders();
        }
      }, HOLD_LOCK_MS);
    }
    g = gesture;
  });

  const finishPointer = (e, cancelled) => {
    if (!g || e.pointerId !== g.id) return;
    clearTimeout(g.holdTimer);
    const done = g;
    g = null;
    canvas.classList.remove("is-panning");
    if (cancelled || done.mode !== "pending") return;

    const now = performance.now();
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;

    if (
      now - state.lastTapTime <= DOUBLE_TAP_MS &&
      Math.hypot(e.clientX - state.lastTapClient[0], e.clientY - state.lastTapClient[1]) < 28
    ) {
      state.lastTapTime = 0;
      clearTapToAuto(true);
      return;
    }

    state.lastTapTime = now;
    state.lastTapClient = [e.clientX, e.clientY];
    // Exact analytical inverse of isotropic `stageTransform()` so touch maps 1:1 to tapped pixel.
    const xf = stageTransform(rect.width, rect.height, state.sceneIdx);
    const nx = clamp((e.clientX - rect.left - xf.ox) / xf.sw, 0.02, 0.98);
    const ny = clamp((e.clientY - rect.top - xf.oy) / xf.sh, 0.02, 0.98);
    state.tapPulseMs = now;
    state.wasm.lab_tap_focus(nx, ny);
    if (!state.playing) {
      for (let i = 0; i < 18; i++) state.wasm.lab_step(PHYSICS_DT_MS);
    }
    renderViewfinders();
  };

  canvas.addEventListener("pointerup", (e) => finishPointer(e, false));
  canvas.addEventListener("pointercancel", (e) => finishPointer(e, true));

  if (isSplitCanvas) {
    canvas.addEventListener("keydown", (e) => {
      if (state.viewMode !== "split") return;
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault();
        const step = e.shiftKey ? 0.1 : 0.04;
        state.splitRatio = clamp(
          state.splitRatio + (e.key === "ArrowRight" ? step : -step),
          0.1,
          0.9
        );
        canvas.setAttribute("aria-valuenow", String(Math.round(state.splitRatio * 100)));
        renderViewfinders();
      }
    });
  }
}

// ---- Non-blocking chunked 100-Shot benchmark (Current, All 12 Scenes, Tracking Stress) ----
function batchRunButtonLabel() {
  return state.batchScope === 2 ? "Run Tracking Stress" : "Run 100-Shot Test";
}

function startBatch() {
  if (!state.wasm || state.batchRunning) return;
  state.batchTotal = state.wasm.lab_batch_begin(100, state.batchScope, state.batchSeed);
  state.batchDone = 0;
  state.batchRunning = true;
  dom.btnBatchRun.textContent = "Running…";
  dom.btnBatchRun.disabled = true;
  dom.btnBatchCancel.hidden = false;
  dom.batchProgressWrap.hidden = false;
  dom.batchProgress.max = state.batchTotal;
  dom.batchProgress.value = 0;
  dom.batchProgressText.textContent = `Running 0 of ${state.batchTotal} paired trials…`;
}

function cancelBatchIfRunning() {
  if (!state.batchRunning) return;
  state.batchRunning = false;
  dom.btnBatchRun.textContent = batchRunButtonLabel();
  dom.btnBatchRun.disabled = false;
  dom.btnBatchCancel.hidden = true;
  dom.batchProgressWrap.hidden = true;
}

function stepBatchChunk() {
  if (!state.batchRunning) return;
  const chunk = state.batchScope === 2 ? 3 : 5;
  const done = state.wasm.lab_batch_step(chunk);
  state.batchDone = done;
  dom.batchProgress.value = done;
  dom.batchProgressText.textContent = `Running ${done} of ${state.batchTotal} paired trials…`;
  if (done >= state.batchTotal) {
    const jsonLen = state.wasm.lab_batch_finish();
    cancelBatchIfRunning();
    if (jsonLen > 0) renderBatchReport(readJson(jsonLen));
  }
}

function renderBatchReport(rep) {
  const { a, b } = rep;
  dom.batchResults.hidden = false;

  const scopeWord = rep.trackingStress
    ? "all 6 dynamic tracking scenes"
    : rep.allScenes
      ? "all 12 scenes"
      : SCENES[state.sceneIdx].name;
  const bIdText = b.medianIdMs !== null && b.medianIdMs > 0 ? `ID ${fmtMs(b.medianIdMs)}, ` : "";
  const bSettleText =
    b.medianSettleMs !== null && b.medianSettleMs > 0
      ? `settle ${fmtMs(b.medianSettleMs)}`
      : `settle —`;
  const aSettleText =
    a.medianSettleMs !== null && a.medianSettleMs > 0 ? fmtMs(a.medianSettleMs) : "—";

  if (rep.trackingStress && b.heldPct !== null && a.heldPct !== null) {
    dom.batchSummary.textContent =
      `Across ${rep.trials} paired tracking runs on ${scopeWord}, System B held the target ` +
      `${Math.round(b.heldPct)}% of frames (${Math.round(b.trackingSharpPct ?? 0)}% sharp, ` +
      `${Math.round(b.swapsPer100 ?? 0)} swaps/100; ${bIdText}${bSettleText}) vs System A at ` +
      `${Math.round(a.heldPct)}% held (${Math.round(a.trackingSharpPct ?? 0)}% sharp, ` +
      `${Math.round(a.swapsPer100 ?? 0)} swaps/100, settle ${aSettleText}; ${b.safetyViolations} safety issues).`;
  } else {
    const deltaSharp = b.sharpPer100 - a.sharpPer100;
    const sign = deltaSharp >= 0 ? "+" : "";
    const fgCount = Math.round(b.falseGreenPer100);
    const fgWord = fgCount === 1 ? "false green lock" : "false green locks";
    dom.batchSummary.textContent =
      `Across ${rep.trials} paired shots on ${scopeWord}, System B delivered ` +
      `${b.sharpPer100.toFixed(0)} sharp photos vs ${a.sharpPer100.toFixed(0)} for System A ` +
      `(${sign}${deltaSharp.toFixed(0)}), typical ${bIdText}${bSettleText} (vs ${aSettleText}), ` +
      `${fgCount} ${fgWord}, and ~${Math.round(b.estShots)} shots per charge (${b.safetyViolations} safety issues).`;
  }

  const optRow = (label, va, vb, lowerBetter, suffix = "") => {
    if (va === null && vb === null) return null;
    const fa = va === null ? "—" : `${va.toFixed(1)}${suffix}`;
    const fb = vb === null ? "—" : `${vb.toFixed(1)}${suffix}`;
    let win = 0;
    if (va !== null && vb !== null && Math.abs(vb - va) > 0.4) {
      win = lowerBetter ? (vb < va ? 1 : -1) : vb > va ? 1 : -1;
    }
    return [label, fa, fb, win];
  };

  const msRow = (label, va, vb, tol = 2) => {
    const ha = va !== null && va !== undefined && Number.isFinite(va) && va > 0;
    const hb = vb !== null && vb !== undefined && Number.isFinite(vb) && vb > 0;
    let win = 0;
    if (ha && hb && Math.abs(vb - va) > tol) win = vb < va ? 1 : -1;
    else if (hb && !ha) win = 1;
    else if (ha && !hb) win = -1;
    return [label, ha ? fmtMs(va) : "—", hb ? fmtMs(vb) : "—", win];
  };

  const sumDropsSwapsA = (a.dropsPer100 ?? 0) + (a.swapsPer100 ?? 0);
  const sumDropsSwapsB = (b.dropsPer100 ?? 0) + (b.swapsPer100 ?? 0);
  const dropsSwapsWin =
    Math.abs(sumDropsSwapsB - sumDropsSwapsA) > 0.5
      ? sumDropsSwapsB < sumDropsSwapsA
        ? 1
        : -1
      : 0;

  const trackingRows =
    a.heldPct !== null || b.heldPct !== null
      ? [
          optRow("Target held (mean)", a.heldPct, b.heldPct, false, "%"),
          optRow("Sharp while tracking", a.trackingSharpPct, b.trackingSharpPct, false, "%"),
          [
            "Drops / swaps (per 100)",
            `${(a.dropsPer100 ?? 0).toFixed(0)} / ${(a.swapsPer100 ?? 0).toFixed(0)}`,
            `${(b.dropsPer100 ?? 0).toFixed(0)} / ${(b.swapsPer100 ?? 0).toFixed(0)}`,
            dropsSwapsWin,
          ],
          msRow("Post-occlusion re-lock", a.medianRelockMs, b.medianRelockMs, 4),
          a.rmsErrCm !== null || b.rmsErrCm !== null
            ? [
                "Tracking distance error",
                fmtCm(a.rmsErrCm),
                fmtCm(b.rmsErrCm),
                a.rmsErrCm !== null && b.rmsErrCm !== null
                  ? b.rmsErrCm + 2 < a.rmsErrCm
                    ? 1
                    : a.rmsErrCm + 2 < b.rmsErrCm
                      ? -1
                      : 0
                  : 0,
              ]
            : null,
        ]
      : [];

  const rows = [
    msRow("Target ID time (median)", a.medianIdMs, b.medianIdMs, 1),
    msRow("Target ID time (slowest 5%)", a.slowIdMs, b.slowIdMs, 2),
    msRow("Focus settle time (median)", a.medianSettleMs, b.medianSettleMs, 3),
    msRow("Focus settle time (slowest 5%)", a.slowSettleMs, b.slowSettleMs, 5),
    ...trackingRows,
    optRow("Sharp photos (per 100)", a.sharpPer100, b.sharpPer100, false),
    optRow("Pin-sharp photos (per 100)", a.pinSharpPer100, b.pinSharpPer100, false),
    optRow("False green locks (per 100)", a.falseGreenPer100, b.falseGreenPer100, true),
    optRow("Visible hunts (per 100)", a.huntsPer100, b.huntsPer100, true),
    optRow("Wrong-way starts (per 100)", a.wrongFirstStepPer100, b.wrongFirstStepPer100, true),
    optRow("Obstacle grabs (per 100)", a.obstacleSnapsPer100, b.obstacleSnapsPer100, true),
    optRow("Honest refusals (%)", a.honestFallbackPer100, b.honestFallbackPer100, false),
    [
      "Energy per photo",
      `${a.totalMj.toFixed(1)} mJ`,
      `${b.totalMj.toFixed(1)} mJ`,
      b.totalMj + 0.5 < a.totalMj ? 1 : a.totalMj + 0.5 < b.totalMj ? -1 : 0,
    ],
    ["Sensor-shift energy", `${a.coilMj.toFixed(1)} mJ`, `${b.coilMj.toFixed(1)} mJ`, 0],
    [
      "Estimated shots / charge",
      `${Math.round(a.estShots)} (of ${Math.round(a.ratedShots)})`,
      `${Math.round(b.estShots)} (of ${Math.round(b.ratedShots)})`,
      0,
    ],
    ["Peak depth shift", `${a.peakAxialUm.toFixed(0)} µm`, `${b.peakAxialUm.toFixed(0)} µm`, 0],
    ["Lens motor handoffs", `${a.coarseHandoffs}`, `${b.coarseHandoffs}`, 0],
    ["Safety & limit issues", `${a.safetyViolations}`, `${b.safetyViolations}`, 0],
  ].filter(Boolean);

  dom.batchTbody.replaceChildren(
    ...rows.map(([label, va, vb, win]) => {
      const tr = document.createElement("tr");
      const td0 = document.createElement("td");
      td0.textContent = label;
      const td1 = document.createElement("td");
      td1.textContent = va;
      if (win < 0) td1.className = "is-win";
      const td2 = document.createElement("td");
      td2.textContent = vb;
      if (win > 0) td2.className = "is-win";
      tr.append(td0, td1, td2);
      return tr;
    })
  );
}

// ---- 100%-local custom photo & live camera feed ----
function pushSourceToEngine(sourceEl, sw, sh) {
  resampleCtx.clearRect(0, 0, LV_W, LV_H);
  resampleCtx.drawImage(sourceEl, 0, 0, sw, sh, 0, 0, LV_W, LV_H);
  const rgba = resampleCtx.getImageData(0, 0, LV_W, LV_H).data;
  const rgb = new Uint8Array(LV_BYTES);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = rgba[i];
    rgb[j + 1] = rgba[i + 1];
    rgb[j + 2] = rgba[i + 2];
  }
  if (uploadBytes(rgb)) {
    state.wasm.lab_set_custom_rgb(LV_BYTES);
  }
}

async function handlePhotoFile(file) {
  if (!file) return;
  stopCustomMedia(false);
  try {
    const bmp = await createImageBitmap(file);
    const maxDim = 960;
    const scale = Math.min(1, maxDim / Math.max(bmp.width, bmp.height));
    const c = document.createElement("canvas");
    c.width = Math.max(64, Math.round(bmp.width * scale));
    c.height = Math.max(48, Math.round(bmp.height * scale));
    c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
    bmp.close?.();
    state.customSourceCanvas = c;
    state.customMediaKind = "photo";
    pushSourceToEngine(c, c.width, c.height);
    dom.mediaStatus.textContent = `Loaded "${file.name}" on device. Tap anywhere to focus.`;
    dom.mediaStatus.hidden = false;
    dom.btnClearMedia.hidden = false;
    closePopovers();
    renderViewfinders();
  } catch {
    dom.mediaStatus.textContent = "Could not decode that image file.";
    dom.mediaStatus.hidden = false;
  }
}

async function toggleWebcam() {
  if (state.customMediaKind === "webcam") {
    stopCustomMedia(true);
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    dom.mediaStatus.textContent = "Live camera is unavailable in this browser.";
    dom.mediaStatus.hidden = false;
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });
    state.webcamStream = stream;
    dom.webcamVideo.srcObject = stream;
    await dom.webcamVideo.play();
    const c = document.createElement("canvas");
    c.width = dom.webcamVideo.videoWidth || 640;
    c.height = dom.webcamVideo.videoHeight || 480;
    state.customSourceCanvas = c;
    state.customMediaKind = "webcam";
    dom.btnWebcam.textContent = "Stop Camera";
    dom.btnClearMedia.hidden = false;
    dom.mediaStatus.textContent = "Live camera running locally (never uploaded).";
    dom.mediaStatus.hidden = false;
    closePopovers();
  } catch {
    dom.mediaStatus.textContent = "Camera permission was declined or no camera was found.";
    dom.mediaStatus.hidden = false;
  }
}

function stopCustomMedia(notifyEngine) {
  if (state.webcamStream) {
    for (const track of state.webcamStream.getTracks()) track.stop();
    state.webcamStream = null;
  }
  dom.webcamVideo.srcObject = null;
  dom.btnWebcam.textContent = "Live Camera";
  state.customMediaKind = null;
  state.customSourceCanvas = null;
  dom.btnClearMedia.hidden = true;
  dom.mediaStatus.hidden = true;
  if (notifyEngine && state.wasm) {
    state.wasm.lab_clear_custom_rgb();
    renderViewfinders();
  }
}

// ---- Optional trained subject/mask weight loading ----
async function loadWeightsBytes(u8, kind, label) {
  if (!uploadBytes(u8)) {
    dom.weightsStatus.textContent = `${label} exceeds upload size limit.`;
    return false;
  }
  const ok =
    kind === "person"
      ? state.wasm.lab_load_person_head(u8.byteLength) !== 0
      : state.wasm.lab_load_mask_head(u8.byteLength) !== 0;
  if (ok) {
    if (kind === "person") state.personHeadLoaded = true;
    else state.maskHeadLoaded = true;
  }
  updateWeightsStatus();
  return ok;
}

function updateWeightsStatus() {
  const parts = [
    state.personHeadLoaded
      ? "Trained subject detector active"
      : "Built-in geometric subject detector active",
  ];
  if (state.maskHeadLoaded) parts.push("trained obstacle mask active");
  dom.weightsStatus.textContent = `${parts.join(" · ")}.`;
}

// ---- Wire all UI controls & keyboard shortcuts ----
function bindControls() {
  dom.btnCamera.addEventListener("click", () => togglePopover("camera"));
  dom.btnScene.addEventListener("click", () => togglePopover("scene"));
  dom.btnExposure.addEventListener("click", () => togglePopover("exposure"));
  dom.btnOverlay.addEventListener("click", () => togglePopover("overlay"));
  dom.btnLab.addEventListener("click", () => setDrawerOpen(!state.drawerOpen));
  dom.btnLabClose.addEventListener("click", () => setDrawerOpen(false));
  dom.btnAuto.addEventListener("click", () => clearTapToAuto(true));

  for (const btn of document.querySelectorAll("[data-close-pop]")) {
    btn.addEventListener("click", closePopovers);
  }
  dom.scrim.addEventListener("click", () => {
    closePopovers();
    if (state.drawerOpen && window.innerWidth <= 1024) setDrawerOpen(false);
  });

  // Two-stage shutter: hold = half-press focus (true release), quick click = capture + 1:1 loupe.
  let shutterPointer = null;
  let shutterHoldTimer = 0;
  let shutterHalfArmed = false;
  cancelPendingShutter = () => {
    clearTimeout(shutterHoldTimer);
    shutterHoldTimer = 0;
    shutterHalfArmed = false;
    state.shutterHolding = false;
    shutterPointer = null;
    dom.btnShutter.classList.remove("is-half");
  };
  dom.btnShutter.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    closePopovers();
    shutterPointer = e.pointerId;
    shutterHalfArmed = false;
    state.shutterHolding = true;
    state.shutterDownMs = performance.now();
    dom.btnShutter.classList.add("is-half");
    // Arm half-press refocus when held (or immediately if standby), keeping settled focus intact for quick capture.
    const t = telemView();
    const isStandby = Math.round(t[TELEM_GLOBAL + 18]) === 0 && Math.round(t[TELEM_GLOBAL + TELEM_SYS + 18]) === 0;
    if (isStandby) {
      shutterHalfArmed = true;
      state.wasm.lab_half_press(1);
    } else {
      clearTimeout(shutterHoldTimer);
      shutterHoldTimer = window.setTimeout(() => {
        if (state.shutterHolding && !shutterHalfArmed) {
          shutterHalfArmed = true;
          state.wasm.lab_half_press(1);
          renderViewfinders();
        }
      }, CLICK_SHUTTER_MS);
    }
    try {
      dom.btnShutter.setPointerCapture(e.pointerId);
    } catch {
      // Ignore synthetic events.
    }
    renderViewfinders();
  });
  const endShutter = (e, cancelled) => {
    if (!state.shutterHolding || (shutterPointer !== null && e.pointerId !== shutterPointer)) {
      return;
    }
    clearTimeout(shutterHoldTimer);
    const heldMs = performance.now() - state.shutterDownMs;
    const wasArmed = shutterHalfArmed;
    shutterHalfArmed = false;
    state.shutterHolding = false;
    shutterPointer = null;
    dom.btnShutter.classList.remove("is-half");
    if (!cancelled && heldMs < CLICK_SHUTTER_MS) {
      triggerFullShutter();
    } else {
      if (!cancelled && !wasArmed) state.wasm.lab_half_press(1);
      state.wasm.lab_half_press(0);
      renderViewfinders();
    }
  };
  dom.btnShutter.addEventListener("pointerup", (e) => endShutter(e, false));
  dom.btnShutter.addEventListener("pointercancel", (e) => endShutter(e, true));
  dom.btnShutter.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      triggerFullShutter();
    }
  });

  dom.btnLoupeClose.addEventListener("click", closeCaptureLoupe);
  dom.btnLoupeDone.addEventListener("click", closeCaptureLoupe);
  dom.loupeModal.addEventListener("click", (e) => {
    if (e.target === dom.loupeModal) closeCaptureLoupe();
  });

  dom.hwPhase.addEventListener("input", () => {
    state.hwPhasePct = Number(dom.hwPhase.value);
    dom.valHwPhase.textContent = `${Math.round(state.hwPhasePct)}% of frame`;
    applyHardwareOverrides();
  });
  dom.hwMotor.addEventListener("input", () => {
    state.hwMotorScale = Number(dom.hwMotor.value);
    dom.valHwMotor.textContent = `${state.hwMotorScale.toFixed(2)}× stock`;
    applyHardwareOverrides();
  });
  dom.hwShiftCap.addEventListener("change", () => {
    state.hwShiftCap = Number(dom.hwShiftCap.value);
    applyHardwareOverrides();
  });
  dom.btnHwReset.addEventListener("click", () => selectCamera(state.cameraIdx));

  for (const btn of dom.patternBlock.querySelectorAll("[data-pattern]")) {
    btn.addEventListener("click", () => {
      state.patternIdx = Number(btn.dataset.pattern);
      state.wasm.lab_set_pattern(state.patternIdx);
      syncSceneControls();
      renderViewfinders();
    });
  }
  for (const btn of dom.popScene.querySelectorAll("[data-obs]")) {
    btn.addEventListener("click", () => {
      const bit = Number(btn.dataset.obs);
      state.obstacleBits ^= bit;
      state.wasm.lab_set_obstacles(state.obstacleBits);
      syncSceneControls();
      renderViewfinders();
    });
  }
  dom.btnWhipPan.addEventListener("click", () => {
    state.wasm.lab_trigger_whip_pan();
    closePopovers();
    showToast("Quick camera pan");
    renderViewfinders();
  });
  dom.btnSceneReset.addEventListener("click", () => {
    resetSession();
    closePopovers();
  });
  dom.inputPhoto.addEventListener("change", () => {
    const f = dom.inputPhoto.files?.[0];
    if (f) handlePhotoFile(f);
    dom.inputPhoto.value = "";
  });
  dom.btnWebcam.addEventListener("click", toggleWebcam);
  dom.btnClearMedia.addEventListener("click", () => stopCustomMedia(true));

  dom.dialAperture.addEventListener("input", () => {
    const f = Math.pow(2, Number(dom.dialAperture.value));
    setApertureLive(f);
  });
  dom.dialLight.addEventListener("input", () => {
    setLightOverride(Number(dom.dialLight.value));
  });
  for (const btn of dom.popExposure.querySelectorAll("[data-light]")) {
    btn.addEventListener("click", () => {
      const v = btn.dataset.light;
      setLightOverride(v === "scene" ? null : Number(v));
    });
  }
  dom.btnTracking.addEventListener("click", () => {
    closePopovers();
    toggleTrackingMode();
  });
  for (const btn of dom.popExposure.querySelectorAll("[data-mode]")) {
    btn.addEventListener("click", () => setFocusMode(Number(btn.dataset.mode)));
  }
  for (const btn of document.querySelectorAll("[data-speed]")) {
    btn.addEventListener("click", () => setMotionSpeed(Number(btn.dataset.speed)));
  }
  if (dom.btnExpPause) {
    dom.btnExpPause.addEventListener("click", () => setPlaying(!state.playing));
  }

  for (const btn of dom.popOverlay.querySelectorAll("[data-overlay]")) {
    btn.addEventListener("click", () => {
      setOverlay(btn.dataset.overlay);
      closePopovers();
    });
  }

  for (const btn of dom.drawer.querySelectorAll("[data-tab]")) {
    btn.addEventListener("click", () => selectTab(btn.dataset.tab));
  }

  for (const btn of dom.drawer.querySelectorAll("[data-view-mode]")) {
    btn.addEventListener("click", () => setViewMode(btn.dataset.viewMode, true));
  }
  for (const btn of dom.drawer.querySelectorAll("[data-single-side]")) {
    btn.addEventListener("click", () => {
      state.singleSide = btn.dataset.singleSide;
      for (const b of dom.drawer.querySelectorAll("[data-single-side]")) {
        b.setAttribute("aria-pressed", String(b.dataset.singleSide === state.singleSide));
      }
      renderViewfinders();
    });
  }
  dom.selPresetA.addEventListener("change", () => {
    state.presetA = Number(dom.selPresetA.value);
    state.wasm.lab_set_preset(0, state.presetA);
    renderViewfinders();
  });
  dom.selPresetB.addEventListener("change", () => {
    state.presetB = Number(dom.selPresetB.value);
    state.wasm.lab_set_preset(1, state.presetB);
    syncBTogglesFromPreset(state.presetB);
    renderViewfinders();
  });
  for (const cb of dom.drawer.querySelectorAll("[data-btog]")) {
    cb.addEventListener("change", () => {
      state.presetB = 8;
      dom.selPresetB.value = "8";
      state.wasm.lab_set_b_toggle(Number(cb.dataset.btog), cb.checked ? 1 : 0);
      renderViewfinders();
    });
  }
  dom.selMaskGrid.addEventListener("change", () => {
    state.presetB = 8;
    dom.selPresetB.value = "8";
    state.wasm.lab_set_b_toggle(1, Number(dom.selMaskGrid.value));
    renderViewfinders();
  });
  dom.selShiftMode.addEventListener("change", () => {
    state.presetB = 8;
    dom.selPresetB.value = "8";
    state.wasm.lab_set_b_toggle(7, Number(dom.selShiftMode.value));
    renderViewfinders();
  });
  dom.selBattery.addEventListener("change", () => {
    state.batteryIdx = Number(dom.selBattery.value);
    state.wasm.lab_set_battery_mode(state.batteryIdx);
    renderViewfinders();
  });

  dom.btnPlay.addEventListener("click", () => setPlaying(!state.playing));
  dom.btnResetAll.addEventListener("click", resetSession);

  for (const btn of dom.drawer.querySelectorAll("[data-batch-scope]")) {
    btn.addEventListener("click", () => {
      const key = btn.dataset.batchScope;
      state.batchScope = key === "tracking" ? 2 : key === "all" ? 1 : 0;
      for (const b of dom.drawer.querySelectorAll("[data-batch-scope]")) {
        b.setAttribute("aria-pressed", String(b.dataset.batchScope === key));
      }
      if (!state.batchRunning) {
        dom.btnBatchRun.textContent = batchRunButtonLabel();
      }
    });
  }
  dom.btnBatchRun.addEventListener("click", startBatch);
  dom.btnBatchCancel.addEventListener("click", cancelBatchIfRunning);

  for (const btn of dom.drawer.querySelectorAll("[data-theme-pick]")) {
    btn.addEventListener("click", () => setTheme(btn.dataset.themePick, true));
  }
  dom.inputPersonW.addEventListener("change", async () => {
    const f = dom.inputPersonW.files?.[0];
    if (f) await loadWeightsBytes(new Uint8Array(await f.arrayBuffer()), "person", f.name);
    dom.inputPersonW.value = "";
  });
  dom.inputMaskW.addEventListener("change", async () => {
    const f = dom.inputMaskW.files?.[0];
    if (f) await loadWeightsBytes(new Uint8Array(await f.arrayBuffer()), "mask", f.name);
    dom.inputMaskW.value = "";
  });

  attachViewfinderGestures(dom.vfA, false);
  attachViewfinderGestures(dom.vfB, false);
  attachViewfinderGestures(dom.vfSplit, true);

  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    const f = e.dataTransfer?.files?.[0];
    if (f && f.type.startsWith("image/")) handlePhotoFile(f);
  });

  window.addEventListener("resize", () => {
    if (!state.userPickedView) {
      const next = window.innerWidth > 1024 ? "dual" : "split";
      if (next !== state.viewMode) setViewMode(next, false);
    }
    updateScrim();
    renderViewfinders();
  });

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (state.loupeOpen) closeCaptureLoupe();
      else if (state.openPopover) closePopovers();
      else if (state.drawerOpen) setDrawerOpen(false);
      return;
    }
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const tag = document.activeElement?.tagName || "";
    const inForm = tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA";

    if (e.code === "Space" && !inForm && tag !== "BUTTON" && !state.loupeOpen) {
      e.preventDefault();
      if (!state.spaceHeld) {
        state.spaceHeld = true;
        dom.btnShutter.classList.add("is-half");
        state.wasm.lab_half_press(1);
        renderViewfinders();
      }
      return;
    }
    if (
      e.key === "Enter" &&
      !inForm &&
      tag !== "BUTTON" &&
      tag !== "SUMMARY" &&
      tag !== "A" &&
      !state.loupeOpen
    ) {
      e.preventDefault();
      triggerFullShutter();
      return;
    }
    if (inForm || state.loupeOpen) return;

    const k = e.key.toLowerCase();
    if (k === "a") {
      clearTapToAuto(true);
    } else if (k === "v") {
      const order = ["dual", "split", "single"];
      setViewMode(order[(order.indexOf(state.viewMode) + 1) % order.length], true);
    } else if (k === "l") {
      setDrawerOpen(!state.drawerOpen);
    } else if (k === "r") {
      resetSession();
    } else if (k === "t") {
      toggleTrackingMode();
    } else if (k >= "1" && k <= "6") {
      setOverlay(OVERLAY_KEYS[Number(k) - 1]);
    }
  });

  window.addEventListener("keyup", (e) => {
    if (e.code === "Space" && state.spaceHeld) {
      state.spaceHeld = false;
      dom.btnShutter.classList.remove("is-half");
      state.wasm?.lab_half_press(0);
      renderViewfinders();
    }
  });
}

let cancelPendingShutter = () => {};

function resetSession() {
  cancelBatchIfRunning();
  cancelPendingShutter();
  state.panX = 0;
  state.panY = 0;
  state.lightOverride = null;
  setMotionSpeed(1.0);
  state.wasm.lab_set_af_lock(0);
  state.wasm.lab_set_ev(0, 0);
  state.wasm.lab_reset();
  state.timeline.length = 0;
  syncSceneControls();
  syncApertureDial();
  showToast("Scene and focus reset");
  renderViewfinders();
}

// ---- Wall-clock synchronized animation loop (true 1.0x speed on 60/120/144 Hz) ----
function onFrame(now) {
  if (state.prevRafMs === 0) state.prevRafMs = now;
  const wallDt = clamp(now - state.prevRafMs, 0, 50);
  state.prevRafMs = now;

  if (state.batchRunning) {
    stepBatchChunk();
  }

  if (
    state.customMediaKind === "webcam" &&
    state.customSourceCanvas &&
    dom.webcamVideo.readyState >= 2
  ) {
    const c = state.customSourceCanvas;
    c.getContext("2d").drawImage(dom.webcamVideo, 0, 0, c.width, c.height);
    if ((state.frameCount & 1) === 0) pushSourceToEngine(c, c.width, c.height);
  }

  if (state.playing && !state.loupeOpen) {
    state.simAccumMs += wallDt * state.motionSpeed;
    let steps = 0;
    while (state.simAccumMs >= PHYSICS_DT_MS && steps < 4) {
      state.wasm.lab_step(PHYSICS_DT_MS);
      state.simAccumMs -= PHYSICS_DT_MS;
      state.frameCount += 1;
      recordTimelineSample(telemView());
      steps += 1;
    }
    if (steps > 0) renderViewfinders();
  }

  window.requestAnimationFrame(onFrame);
}

// ---- Bootstrap ----
async function boot() {
  const params = new URLSearchParams(window.location.search);
  let initialTheme = "light";
  if (params.get("theme") === "dark" || params.get("theme") === "light") {
    initialTheme = params.get("theme");
  } else {
    try {
      const saved = localStorage.getItem("af-lab-theme");
      if (saved === "dark" || saved === "light") initialTheme = saved;
    } catch {
      // Ignore unavailable storage.
    }
  }
  document.documentElement.dataset.theme = initialTheme;
  state.theme = initialTheme;

  let instance;
  const resp = await fetch("./gr_af_lab_wasm.wasm");
  if (!resp.ok) throw new Error(`Engine fetch failed (${resp.status})`);
  if (WebAssembly.instantiateStreaming) {
    try {
      ({ instance } = await WebAssembly.instantiateStreaming(resp, {}));
    } catch {
      const buf = await (await fetch("./gr_af_lab_wasm.wasm")).arrayBuffer();
      ({ instance } = await WebAssembly.instantiate(buf, {}));
    }
  } else {
    ({ instance } = await WebAssembly.instantiate(await resp.arrayBuffer(), {}));
  }

  state.wasm = instance.exports;
  state.mem = state.wasm.memory;
  state.wasm.lab_init(DEFAULT_SEED_LO, DEFAULT_SEED_HI);

  try {
    const wResp = await fetch("./person_head_nano_v1.q7");
    if (wResp.ok) {
      const u8 = new Uint8Array(await wResp.arrayBuffer());
      await loadWeightsBytes(u8, "person", "person_head_nano_v1.q7");
    }
  } catch {
    // Geometric subject detector remains active.
  }
  updateWeightsStatus();

  const catLen = state.wasm.lab_build_catalog();
  const cat = readJson(catLen);
  state.cameras = cat.cameras || [];
  state.personHeadLoaded = Boolean(cat.personHeadLoaded);
  state.maskHeadLoaded = Boolean(cat.maskHeadLoaded);
  updateWeightsStatus();

  // Guarantee boot in Scene 1 (Daylight Street Portrait), Stock vs Whole-System + Sensor Shift.
  state.sceneIdx = 0;
  state.presetA = 0;
  state.presetB = 6;
  state.wasm.lab_set_camera(0);
  state.wasm.lab_set_scene(0);
  state.wasm.lab_set_preset(0, 0);
  state.wasm.lab_set_preset(1, 6);
  syncBTogglesFromPreset(6);

  buildCameraList();
  buildSceneList();
  syncApertureDial();
  syncSceneControls();
  bindControls();
  setTheme(initialTheme, false);
  setViewMode(window.innerWidth > 1024 ? "dual" : "split", false);

  state.wasm.lab_step(PHYSICS_DT_MS);
  recordTimelineSample(telemView());
  renderViewfinders();
  window.requestAnimationFrame(onFrame);
}

boot().catch((err) => {
  dom.toast.textContent = `Could not start autofocus engine: ${err?.message || err}`;
  dom.toast.hidden = false;
});
