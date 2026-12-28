// Autofocus Lab — Interactive Multi-Camera Autofocus Comparison
// Zero external dependencies, zero inline style mutations (strict CSP style-src 'self'),
// single-source-of-truth rendering & telemetry driven by gr_af_lab_wasm.wasm.

const DEFAULT_SEED_LO = 20261227;
const DEFAULT_SEED_HI = 0;
const TELEM_GLOBAL = 64;
const TELEM_SYS = 128;
const TELEM_OPTICS = TELEM_GLOBAL + 2 * TELEM_SYS; // [320..328]: fovScale, focalMm, sensorW, sensorH, equiv35, hfovDeg, worldPanX, worldPanY
const REF_PINHOLE_FOCAL_MM = 18.3;
const REF_PINHOLE_SENSOR_W_MM = 23.5;
const PINHOLE_AXIS_X = 0.5;
const PINHOLE_AXIS_Y = 0.4; // exact 1:1 parity with `sim/wasm/src/scene.rs::PINHOLE_AXIS_Y`
const PINHOLE_FOV_SCALE_MIN = 0.25; // exact 1:1 parity with `sim/wasm/src/plant.rs::PINHOLE_FOV_SCALE_RANGE`
const PINHOLE_FOV_SCALE_MAX = 24.0;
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

// Grouped Scene menu ordering: Dynamic Tracking (6, Erratic Sprint & Stop first) and Still & Obstacles (6).
const SCENE_GROUPS = [
  { heading: "Dynamic Tracking", indices: [9, 8, 10, 11, 4, 5] },
  { heading: "Still & Obstacles", indices: [0, 1, 2, 3, 6, 7] },
];

const FLAGSHIP_TRACKING_SCENE = 9;
const NARROW_SCENE_SHORT = {
  0: "Portrait",
  1: "Close-Up",
  3: "Fence",
  4: "Walk & Pole",
  5: "Whip-Pan",
  7: "Blinds",
  8: "Crossover",
  10: "Fence Walk",
  11: "Cafe Walk",
};

function shortSceneTitle(sceneIdx, ultraCompact = false) {
  if (ultraCompact && NARROW_SCENE_SHORT[sceneIdx]) return NARROW_SCENE_SHORT[sceneIdx];
  return SCENES[sceneIdx].short;
}

const PRESET_TOGGLES = [
  // [tracking, maskGrid (0 = unmasked), phase, cross, dfd, dark, stripe, shift] — exact parity w/ AfSystemConfig::for_preset
  [true, 0, true, false, true, false, false, 0], // 0: CameraStock (faithful per-camera StockCameraAf)
  [false, 0, false, false, true, false, false, 0], // 1: Single-Point (Contrast Climb)
  [true, 0, true, false, true, false, false, 0], // 2: Face Track (Unmasked) / (Contrast)
  [true, 16, true, false, true, false, false, 0], // 3: Obstacle-Masked Track
  [false, 0, true, false, true, true, true, 0], // 4: Single-Point + Kalman Servo
  [true, 16, true, true, true, true, true, 0], // 5: Custom Cooperative (Lens)
  [true, 16, true, true, true, true, true, 3], // 6: Custom Cooperative + Shift
  [true, 16, true, true, true, true, true, 0], // 7: Internal diagnostic upper bound (not in UI)
  [true, 16, true, true, true, true, true, 0], // 8: Custom (Manual Switches)
  [false, 0, true, false, true, false, false, 0], // 9: Single-Point Baseline (Phase + Contrast) / (Contrast)
];

const BATTERY_GATE_SHORT = [
  "zero-idle wake/rest",
  "quick-wake standby",
  "continuous standby",
  "always-warm hold",
];

function computeHorizontalFovDeg(sensorWMm, focalMm) {
  const sw = Math.max(1, Number(sensorWMm) || 23.3);
  const f = Math.max(1, Number(focalMm) || 18.3);
  return 2 * Math.atan(sw / (2 * f)) * (180 / Math.PI);
}

function computeEquiv35Mm(focalMm, sensorWMm, sensorHMm) {
  const sw = Math.max(1, Number(sensorWMm) || 23.3);
  const sh = Math.max(1, Number(sensorHMm) || sw * (2 / 3));
  const diag = Math.max(4, Math.hypot(sw, sh));
  return Math.max(1, Number(focalMm) || 18.3) * (43.266615 / diag);
}

function computePinholeFovScale(focalMm, sensorWMm) {
  const sw = Math.max(1, Number(sensorWMm) || 23.3);
  const f = Math.max(1, Number(focalMm) || 18.3);
  const ratio = (f / sw) / (REF_PINHOLE_FOCAL_MM / REF_PINHOLE_SENSOR_W_MM);
  return clamp(ratio, PINHOLE_FOV_SCALE_MIN, PINHOLE_FOV_SCALE_MAX);
}

function formatFocalFov(focalMm, equiv35Mm, hfovDeg) {
  return `${Number(focalMm).toFixed(1)} mm (${Math.round(equiv35Mm)} mm eq. · ${Math.round(hfovDeg)}°)`;
}

function effectiveHardwareCaps(t = null) {
  const cam = currentCam();
  const hasOpt = t && t.length >= TELEM_OPTICS + 6 && t[TELEM_OPTICS] > 0.05;
  const focalMm = hasOpt ? t[TELEM_OPTICS + 1] : (state.hwFocalMm ?? cam.focalMm ?? 18.3);
  const sensorW = hasOpt ? t[TELEM_OPTICS + 2] : (state.hwSensorW ?? cam.sensorW ?? 23.3);
  const baseAspect = (cam.sensorH || 15.5) / Math.max(1, cam.sensorW || 23.3);
  const sensorH = hasOpt ? t[TELEM_OPTICS + 3] : sensorW * baseAspect;
  const equiv35Mm = hasOpt
    ? t[TELEM_OPTICS + 4]
    : computeEquiv35Mm(focalMm, sensorW, sensorH);
  const hfovDeg = hasOpt
    ? t[TELEM_OPTICS + 5]
    : computeHorizontalFovDeg(sensorW, focalMm);
  const fovScale = hasOpt ? t[TELEM_OPTICS] : computePinholeFovScale(focalMm, sensorW);
  const basePhasePct =
    cam.phaseKind === "contrast_only" || (cam.phaseAreaPct || 0) < 0.5
      ? 0
      : Number(cam.phaseAreaPct) || 0;
  const phasePct =
    state.hwPhasePct !== null ? clamp(Number(state.hwPhasePct) || 0, 0, 98) : basePhasePct;
  const hasPhase = phasePct >= 0.5;
  const hasShift =
    state.hwShiftCap === 2 ? false : state.hwShiftCap === 1 ? true : Boolean(cam.hasIbis);
  const isSimShift = state.hwShiftCap === 1 && !cam.hasIbis;
  const contrastHz = Math.round(Number(cam.maxContrastHz) || 60);
  const contrastLabel =
    contrastHz >= 200 ? `${contrastHz}/s contrast only` : "contrast only";
  const phaseLabel = hasPhase
    ? `${Math.round(phasePct)}% phase + contrast`
    : contrastLabel;
  return {
    cam,
    focalMm,
    sensorW,
    sensorH,
    equiv35Mm,
    hfovDeg,
    fovScale,
    phasePct,
    hasPhase,
    hasShift,
    isSimShift,
    contrastHz,
    contrastLabel,
    phaseLabel,
  };
}

// Active Fujifilm continuous-focus Custom Set (1..5) exported from WASM `FUJI_AFC_PRESETS`.
function activeFujiSet() {
  const list = state.fujiAfcSets || [];
  return list.find((s) => Number(s.set) === state.fujiAfcSet) || list[0] || null;
}

// Expands raw technical acronyms inside WASM-exported `StockAfDescriptor` strings into plain
// English while preserving every numeric parameter verbatim (zero duplicated descriptor text).
function plainEnglishStockText(raw, fujiSet = null) {
  if (!raw) return "";
  const holdText = fujiSet
    ? `Set ${fujiSet.set}: ${Math.round(fujiSet.holdMs)} ms`
    : "Custom Set hold";
  return String(raw)
    .replace(/\b0\.0417 pair density\b/g, "4.17% phase-pair density")
    .replace(/\bT_hold\b/g, holdText)
    .replace(/\bPDAF\/DFD\b/g, "phase or depth-from-defocus")
    .replace(/\bPDAF\b/g, "phase")
    .replace(/\bCDAF\b/g, "contrast")
    .replace(/\bCAF\b/g, "contrast scan")
    .replace(/\bDFD\b/g, "depth-from-defocus")
    .replace(/\bnon-DNN\b/g, "non-neural")
    .replace(/\bDNN\b/g, "neural net")
    .replace(/\bCNN\b/g, "neural net")
    .replace(/\bSSD\b/g, "squared-difference match")
    .replace(/\bLSQ\b/g, "least-squares")
    .replace(/\bROI\b/g, "focus box")
    .replace(/\bIoU\b/g, "box overlap")
    .replace(/\bVCM\/USM\b/g, "voice-coil/ultrasonic")
    .replace(/\bOIS PZ\b/g, "stabilized power-zoom")
    .replace(/\bAF-C\b/g, "continuous focus")
    .replace(/\bAF-S\b/g, "single-shot focus")
    .replace(/\bAFC\b/g, "continuous focus")
    .replace(/\bAFF\b/g, "flexible-focus")
    .replace(/\bFace\/Eye AF\b/g, "face/eye focus")
    .replace(/\bEye AF\b/g, "eye focus")
    .replace(/\bcontrast AF\b/g, "contrast focus")
    .replace(/\bDOF\/s\b/g, "depth-zones/s")
    .replace(/\bDoF\b/g, "depth of focus")
    .replace(/\bDOF\b/g, "depth of focus")
    .replace(/\bEV\b/g, "light stops")
    .replace(/\b1D\b/g, "one-axis")
    .replace(/\bum\/pls\b/g, "µm/step")
    .replace(/\bum\/st\b/g, "µm/step")
    .replace(/\b(\d+(?:\.\d+)?)\s*um\b/g, "$1 µm")
    .replace(/\b(\d+)-pls\b/g, "$1-step")
    .replace(/\b(\d+)-pt\b/g, "$1-point")
    .replace(/\b(?:pps|sps)\b/g, "steps/s")
    .replace(/\bm\/s\^2\b/g, "m/s²")
    .replace(/\b(\d+)x(\d+)\b/g, "$1×$2")
    .replace(/\b(\d+)x\b/g, "$1×")
    .replace(/\+\/-/g, "±")
    .replace(/<=/g, "≤")
    .replace(/>=/g, "≥")
    .replace(/->/g, "→")
    .replace(/\s@\s/g, " at ")
    .replace(/\bluma\b/g, "brightness")
    .replace(/\bn≥(\d+(?:\/\d+)?)\b/g, "$1+ samples");
}

function presetProvenanceLabel(presetIdx, caps, includeFujiSet = false) {
  if (presetIdx === 0) {
    const sa = caps.cam?.stockAf;
    const base = sa?.provenanceLabel || "Firmware-verified";
    if (includeFujiSet && sa?.isFuji) {
      return `${base} · Set ${state.fujiAfcSet}`;
    }
    return base;
  }
  if (presetIdx === 5 || presetIdx === 6 || presetIdx === 8) {
    return "Open custom";
  }
  return "Open baseline";
}

// Honest, capability-adapted preset menu name (never claims phase on 0%-phase bodies,
// never claims shift on fixed-sensor bodies, and reads camera-stock labels straight from WASM).
function presetMenuLabel(presetIdx, caps) {
  switch (presetIdx) {
    case 0: {
      const sa = caps.cam?.stockAf;
      const name = sa?.pillLabel || "Camera Stock";
      return sa?.provenanceLabel ? `${name} (${sa.provenanceLabel})` : name;
    }
    case 9:
      return caps.hasPhase
        ? "Single-Point Baseline (Phase + Contrast)"
        : "Single-Point Baseline (Contrast)";
    case 1:
      return "Single-Point (Contrast Climb)";
    case 2:
      return caps.hasPhase ? "Face Track (Unmasked)" : "Face Track (Contrast)";
    case 3:
      return caps.hasPhase ? "Obstacle-Masked Track" : "Obstacle-Masked Track (Contrast)";
    case 4:
      return "Single-Point + Kalman Servo";
    case 5:
      return "Custom Cooperative (Lens)";
    case 6:
      return caps.hasShift
        ? "Custom Cooperative + Shift"
        : "Custom Cooperative + Shift (Lens Only)";
    default:
      return "Custom (Manual Switches)";
  }
}

// Concise, capability-adapted viewfinder pill & benchmark label (never claims "+ Shift" on
// fixed-sensor bodies and never claims "Phase" on 0%-phase contrast-only bodies).
function presetPillLabel(presetIdx, caps) {
  switch (presetIdx) {
    case 0:
      return caps.cam?.stockAf?.pillLabel || "Camera Stock";
    case 9:
      return caps.hasPhase ? "Single-Point (Phase)" : "Single-Point (Contrast)";
    case 1:
      return "Single-Point (Contrast)";
    case 2:
      return caps.hasPhase ? "Face Track (Unmasked)" : "Face Track (Contrast)";
    case 3:
      return "Obstacle-Masked Track";
    case 4:
      return "Single-Point + Kalman";
    case 5:
      return "Custom Cooperative";
    case 6:
      return caps.hasShift ? "Custom Cooperative + Shift" : "Custom Cooperative";
    default:
      return "Custom (Manual)";
  }
}

// Compact, capability-adapted pill label for medium-width panes (e.g. 375–459 px mobile stacked
// A/B and split view): keeps algorithm + hardware honesty visible with zero ellipsis.
function presetCompactLabel(presetIdx, caps) {
  switch (presetIdx) {
    case 0:
      return caps.cam?.stockAf?.compactLabel || "Stock";
    case 9:
      return caps.hasPhase ? "1-Pt (Phase)" : "1-Pt (Contrast)";
    case 1:
      return "1-Pt (Contrast)";
    case 2:
      return caps.hasPhase ? "Face (Unmasked)" : "Face (Contrast)";
    case 3:
      return "Masked Track";
    case 4:
      return "1-Pt + Kalman";
    case 5:
      return "Custom Coop";
    case 6:
      return caps.hasShift ? "Coop + Shift" : "Custom Coop";
    default:
      return "Custom";
  }
}

function toggleRowToConfig(row, reactive, cooperative) {
  return {
    tracking: Boolean(row[0]),
    maskGrid: Number(row[1]),
    phase: Boolean(row[2]),
    cross: Boolean(row[3]),
    dfd: Boolean(row[4]),
    dark: Boolean(row[5]),
    stripe: Boolean(row[6]),
    shift: Number(row[7]),
    reactive,
    cooperative,
  };
}

function presetStageConfig(presetIdx, side) {
  if (presetIdx === 8) {
    const saved = state.customToggles?.[side] || PRESET_TOGGLES[8];
    return toggleRowToConfig(saved, false, true);
  }
  const row = PRESET_TOGGLES[presetIdx] || PRESET_TOGGLES[9];
  const reactive = presetIdx === 9 || presetIdx === 1 || presetIdx === 2 || presetIdx === 3;
  const cooperative = presetIdx === 5 || presetIdx === 6 || presetIdx === 7;
  return toggleRowToConfig(row, reactive, cooperative);
}

// Exact 4-stage comparison rows: [Detection, Tracking, Depth fusion, Drive & power].
function describeFourStages(presetIdx, side, caps) {
  if (presetIdx === 0 && caps.cam?.stockAf) {
    const sa = caps.cam.stockAf;
    const fuji = sa.isFuji ? activeFujiSet() : null;
    const det = `${plainEnglishStockText(sa.detection, fuji)}; no obstacle mask`;
    const trk = plainEnglishStockText(sa.tracking, fuji);
    let fus = plainEnglishStockText(sa.fusion, fuji);
    if (fuji) {
      fus = `${fus} (${fuji.name})`;
    }
    if (state.hwPhasePct !== null && !caps.hasPhase && caps.cam.phaseAreaPct >= 0.5) {
      fus = `${fus} · phase slider set to 0%`;
    }
    const drv = `${plainEnglishStockText(sa.drive, fuji)}; lens-only, no wake/rest power gate`;
    return [det, trk, fus, drv];
  }

  const cfg = presetStageConfig(presetIdx, side);
  const usePhase = cfg.phase && caps.hasPhase;
  const hasMask = cfg.tracking && cfg.maskGrid > 0;
  const scopeWord = hasMask
    ? `Masked (${cfg.maskGrid}×${cfg.maskGrid})`
    : cfg.tracking
      ? "Unmasked box"
      : "Unmasked zone";

  // 1. Detection
  let s1;
  if (!cfg.tracking) {
    s1 = "Fixed single-point center zone (or tap); no subject detector or mask";
  } else if (!hasMask) {
    s1 = "Face, eye & tap-spot detector; no foreground obstacle mask";
  } else {
    s1 = `Face, eye, body & tap detector + ${cfg.maskGrid}×${cfg.maskGrid} foreground obstacle mask`;
  }

  // 2. Tracking
  let s2;
  if (!cfg.tracking) {
    s2 = "Stationary focus box (no subject tracking or occlusion coast)";
  } else if (!hasMask) {
    s2 = "Single-box follower; no appearance re-ID or obstacle-mask coast";
  } else {
    s2 = "Appearance re-ID + 950 ms occlusion coast across foreground cover";
  }

  // 3. Depth fusion
  let cue;
  if (usePhase && cfg.dfd) {
    cue = `${Math.round(caps.phasePct)}% phase + contrast`;
  } else if (usePhase) {
    cue = `${Math.round(caps.phasePct)}% phase only (contrast fallback off)`;
  } else if (cfg.dfd) {
    cue =
      !caps.hasPhase
        ? caps.contrastLabel
        : "contrast climb only (phase ignored)";
  } else {
    cue = "distance backup only (phase & contrast off)";
  }
  let s3;
  if (cfg.reactive) {
    const noExtras =
      presetIdx === 2
        ? "; no torso borrow, blur-change, dark stack, or 2-peak probe"
        : "";
    s3 = `${scopeWord}: ${cue}; reactive step, no velocity lead${noExtras}`;
  } else {
    const extras = [];
    if (cfg.cross && usePhase && caps.phasePct < 95) extras.push("torso borrow");
    if (cfg.dfd) extras.push("2-frame blur-change");
    if (cfg.dark) extras.push("dark stack");
    if (cfg.stripe) extras.push("2-peak pattern probe");
    const servo = usePhase
      ? "Kalman velocity-lead servo"
      : "Lorentzian contrast servo";
    s3 = `${scopeWord}: ${cue}${extras.length ? ` + ${extras.join(" + ")}` : ""} + ${servo}`;
  }

  // 4. Drive & power
  const shiftStage = caps.hasShift ? cfg.shift : 0;
  const hwFixedNote = caps.hasShift ? "sensor shift off" : "fixed sensor";
  let act;
  if (shiftStage === 3) {
    act = caps.isSimShift
      ? "Seated lens + ±160 µm simulated sensor shift"
      : "Seated lens + ±160 µm sensor shift";
  } else if (shiftStage === 2) {
    act = "Seated lens + ±20 µm axial micro-dither";
  } else if (shiftStage === 1) {
    act = "Seated lens + lateral shake-cancel shift";
  } else if (cfg.shift > 0 && !caps.hasShift) {
    act = "Seated lens only (fixed sensor — no shift hardware)";
  } else if (cfg.reactive) {
    act = `Lens motor only (${hwFixedNote})`;
  } else {
    act = `Backlash-seated lens (${hwFixedNote})`;
  }
  const pwr = cfg.cooperative
    ? `${BATTERY_GATE_SHORT[state.batteryIdx] || BATTERY_GATE_SHORT[0]} gate`
    : "no wake/rest power gate";
  const s4 = `${act}; ${pwr}`;

  return [s1, s2, s3, s4];
}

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
  fujiAfcSets: [],
  cameraIdx: 0,
  sceneIdx: FLAGSHIP_TRACKING_SCENE,
  patternIdx: 0,
  obstacleBits: 0,
  presetA: 0,
  presetB: 6,
  fujiAfcSet: 1,
  editSide: 1,
  customToggles: [PRESET_TOGGLES[0].slice(), PRESET_TOGGLES[6].slice()],
  modeIdx: 3,
  batteryIdx: 0,
  apertureOverride: null,
  lightOverride: null,
  hwFocalMm: null,
  hwSensorW: null,
  hwPhasePct: null,
  hwMotorScale: 1.0,
  hwShiftCap: 0,
  overlay: "off",
  viewMode: "dual",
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
  splitDragging: false,
  panning: false,
  prevRafMs: 0,
  simAccumMs: 0,
  frameCount: 0,
  timeline: [],
  toastTimer: 0,
  personHeadLoaded: false,
  maskHeadLoaded: false,
  reducedMotion: window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches ?? false,
};

// ---- Reusable offscreen rendering buffers (zero per-frame DOM allocations or resizes) ----
const sceneBufA = document.createElement("canvas");
const sceneBufB = document.createElement("canvas");
const frameBufA = document.createElement("canvas");
const frameBufB = document.createElement("canvas");
const frameCtxA = frameBufA.getContext("2d", { alpha: false });
const frameCtxB = frameBufB.getContext("2d", { alpha: false });
const opaqueCtxCache = new WeakMap();
function getOpaqueCtx(canvas) {
  let ctx = opaqueCtxCache.get(canvas);
  if (!ctx) {
    ctx = canvas.getContext("2d", { alpha: false }) || canvas.getContext("2d");
    opaqueCtxCache.set(canvas, ctx);
  }
  return ctx;
}
opaqueCtxCache.set(frameBufA, frameCtxA);
opaqueCtxCache.set(frameBufB, frameCtxB);
// Fixed-tier offscreen blur scratch pool (zero per-frame resizes AND tight backing-store bounds so
// 2D canvas `ctx.filter = blur(...)` never allocates a full-frame surface for downsampled/local planes).
const BLUR_POOL_DIMS = [
  [128, 128],
  [192, 160],
  [256, 224],
  [352, 288],
  [448, 384],
];
const blurPool = BLUR_POOL_DIMS.map(([pw, ph]) => ({
  w: pw,
  h: ph,
  src: null,
  dst: null,
  sctx: null,
  dctx: null,
}));
function acquireBlurTier(tw, th) {
  let slot = blurPool[blurPool.length - 1];
  for (let i = 0; i < blurPool.length; i++) {
    if (tw <= blurPool[i].w && th <= blurPool[i].h) {
      slot = blurPool[i];
      break;
    }
  }
  if (!slot.src) {
    slot.src = document.createElement("canvas");
    slot.src.width = Math.max(slot.w, (tw + 63) & ~63);
    slot.src.height = Math.max(slot.h, (th + 63) & ~63);
    slot.sctx = slot.src.getContext("2d");
    slot.dst = document.createElement("canvas");
    slot.dst.width = slot.src.width;
    slot.dst.height = slot.src.height;
    slot.dctx = slot.dst.getContext("2d");
  } else if (slot.src.width < tw || slot.src.height < th) {
    const nw = Math.max(slot.src.width, (tw + 63) & ~63);
    const nh = Math.max(slot.src.height, (th + 63) & ~63);
    slot.src.width = nw;
    slot.src.height = nh;
    slot.dst.width = nw;
    slot.dst.height = nh;
  }
  return slot;
}
// 6-slot LRU cache for blurred static street/cafe/bokeh backdrops (shared across A and B panes),
// plus 2-slot caches for static blurred chain-link fence, stone pillar, and foreground cafe table.
const bgCachePool = Array.from({ length: 6 }, () => {
  const canvas = document.createElement("canvas");
  return { canvas, ctx: canvas.getContext("2d", { alpha: false }), key: "", stamp: 0 };
});
const fenceCachePool = Array.from({ length: 2 }, () => {
  const canvas = document.createElement("canvas");
  return { canvas, ctx: canvas.getContext("2d"), key: "", stamp: 0 };
});
const pillarCachePool = Array.from({ length: 2 }, () => {
  const canvas = document.createElement("canvas");
  return { canvas, ctx: canvas.getContext("2d"), key: "", stamp: 0, vx0: 0 };
});
const fgCupCachePool = Array.from({ length: 2 }, () => {
  const canvas = document.createElement("canvas");
  return { canvas, ctx: canvas.getContext("2d"), key: "", stamp: 0, vx0: 0, vy0: 0 };
});
let layerCacheTick = 0;
function acquireLayerCache(pool, key) {
  layerCacheTick += 1;
  let oldest = pool[0];
  for (let i = 0; i < pool.length; i++) {
    const slot = pool[i];
    if (slot.key === key) {
      slot.stamp = layerCacheTick;
      return { slot, hit: true };
    }
    if (slot.stamp < oldest.stamp) oldest = slot;
  }
  oldest.stamp = layerCacheTick;
  return { slot: oldest, hit: false };
}
const renderCache = {
  sceneKeyA: "",
  sceneKeyB: "",
  frameKeyA: "",
  frameKeyB: "",
  prefilledSceneKeyB: "",
  lastSplitAria: 50,
};
const canvasGeomCache = new Map();

function invalidateRenderCaches() {
  renderCache.sceneKeyA = "";
  renderCache.sceneKeyB = "";
  renderCache.frameKeyA = "";
  renderCache.frameKeyB = "";
  renderCache.prefilledSceneKeyB = "";
}

function invalidateCanvasGeom(canvas = null) {
  if (canvas) {
    canvasGeomCache.delete(canvas);
    return;
  }
  canvasGeomCache.clear();
}

const peakBuf = document.createElement("canvas");
peakBuf.width = 240;
peakBuf.height = 180;
const peakOut = document.createElement("canvas");
peakOut.width = 240;
peakOut.height = 180;
const peakCtx = peakBuf.getContext("2d", { willReadFrequently: true });
const peakOutCtx = peakOut.getContext("2d");
const peakImg = peakOutCtx.createImageData(240, 180);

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
    img.data[i + 3] = Math.min(255, Math.round(delta * 0.95));
  }
  gctx.putImageData(img, 0, 0);
})();
const grainPattern = grainTile.getContext("2d").createPattern(grainTile, "repeat");
function initGrainOverlays() {
  if (!grainPattern) return;
  for (const gc of document.querySelectorAll(".vf-grain")) {
    gc.width = 512;
    gc.height = 384;
    const gctx = gc.getContext("2d");
    gctx.fillStyle = grainPattern;
    gctx.fillRect(0, 0, gc.width, gc.height);
  }
}

const $ = (id) => document.getElementById(id);

const dom = {
  shell: $("app-shell"),
  btnCamera: $("btn-camera"),
  lblCamera: $("lbl-camera"),
  btnScene: $("btn-scene"),
  lblScene: $("lbl-scene"),
  topViewGroup: $("top-view-group"),
  btnTopSingle: $("btn-top-single"),
  btnViewCycle: $("btn-view-cycle"),
  lblViewCycle: $("lbl-view-cycle"),
  btnLab: $("btn-lab"),
  btnExposure: $("btn-exposure"),
  lblExposure: $("lbl-exposure"),
  btnAuto: $("btn-auto"),
  btnShutter: $("btn-shutter"),
  btnTracking: $("btn-tracking"),
  lblTracking: $("lbl-tracking"),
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
  camFovBar: $("cam-fov-bar"),
  camList: $("cam-list"),
  hwFocal: $("hw-focal"),
  valHwFocal: $("val-hw-focal"),
  hwSensorW: $("hw-sensor-w"),
  valHwSensorW: $("val-hw-sensor-w"),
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
  fujiSetField: $("fuji-set-field"),
  selFujiSet: $("sel-fuji-set"),
  fujiSetHint: $("fuji-set-hint"),
  algoHw: $("algo-hw"),
  algoProvBadge: $("algo-prov-badge"),
  algoProvTitle: $("algo-prov-title"),
  algoProvNote: $("algo-prov-note"),
  algoSummary: $("algo-summary"),
  algoAS: [$("algo-a-s1"), $("algo-a-s2"), $("algo-a-s3"), $("algo-a-s4")],
  algoBS: [$("algo-b-s1"), $("algo-b-s2"), $("algo-b-s3"), $("algo-b-s4")],
  btnPlay: $("btn-play"),
  btnExpPause: $("btn-exp-pause"),
  btnResetAll: $("btn-reset-all"),
  selMaskGrid: $("sel-mask-grid"),
  selShiftMode: $("sel-shift-mode"),
  lblShiftProv: $("lbl-shift-prov"),
  selBattery: $("sel-battery"),
  whyTagA: $("why-tag-a"),
  whyTagB: $("why-tag-b"),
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
  inspectThA: $("inspect-th-a"),
  inspectThB: $("inspect-th-b"),
  inspectTbody: $("inspect-tbody"),
  btnBatchRun: $("btn-batch-run"),
  btnBatchCancel: $("btn-batch-cancel"),
  batchProgressWrap: $("batch-progress-wrap"),
  batchProgress: $("batch-progress"),
  batchProgressText: $("batch-progress-text"),
  batchResults: $("batch-results"),
  batchSummary: $("batch-summary"),
  batchThA: $("batch-th-a"),
  batchThB: $("batch-th-b"),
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
      phaseAreaPct: 62.5,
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
  if (state.modeIdx === 1 && Boolean(SCENES[state.sceneIdx]?.dynamic)) {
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

function shortCameraTitle(cam, compact = false, ultraCompact = false) {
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
      .replace(/\s+f\/\d+(?:\.\d+)?\b/i, "")
      .trim();
    if (ultraCompact) {
      clean = clean
        .replace(/^Ref\s+Contrast$/i, "Contrast")
        .replace(/^Ref\s+Hybrid$/i, "Hybrid")
        .replace(/^Ref\s+(\d+mm)\s+Contrast$/i, "Ref $1");
      return clean;
    }
  }
  const eqMm =
    state.hwFocalMm !== null || state.hwSensorW !== null
      ? Math.round(effectiveHardwareCaps().equiv35Mm)
      : Math.round(cam.equiv35Mm);
  return `${clean} · ${eqMm}mm`;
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

// ---- Exact rectilinear pinhole FoV & world plane rectangles (1:1 w/ sim/wasm/src/scene.rs) ----
function pinholeProjX(x, fovScale = 1) {
  return PINHOLE_AXIS_X + (x - PINHOLE_AXIS_X) * fovScale;
}

function pinholeProjY(y, fovScale = 1) {
  return PINHOLE_AXIS_Y + (y - PINHOLE_AXIS_Y) * fovScale;
}

function pinholeProjRect(r, fovScale = 1) {
  return [
    pinholeProjX(r[0], fovScale),
    pinholeProjY(r[1], fovScale),
    pinholeProjX(r[2], fovScale),
    pinholeProjY(r[3], fovScale),
  ];
}

function applyPinholeCanvasTransform(c, w, h, fovScale) {
  if (!Number.isFinite(fovScale) || Math.abs(fovScale - 1) < 1e-5) return;
  const ax = PINHOLE_AXIS_X * w;
  const ay = PINHOLE_AXIS_Y * h;
  c.translate(ax, ay);
  c.scale(fovScale, fovScale);
  c.translate(-ax, -ay);
}

function worldBleedPad(w, h, fovScale = 1) {
  const inv = 1 / clamp(Number.isFinite(fovScale) ? fovScale : 1, PINHOLE_FOV_SCALE_MIN, 1);
  return Math.ceil(Math.max(w, h) * Math.max(0.14, (inv - 1) * 0.72 + 0.18));
}

function foregroundRect(kind, worldPanX, worldPanY, fovScale = 1) {
  if (kind === 7) return null;
  const px = worldPanX * 1.15;
  const py = worldPanY * 1.15;
  const b = kind === 1 ? [0.05, 0.72, 0.28, 0.99] : [0.04, 0.78, 0.25, 0.99];
  return pinholeProjRect([b[0] + px, b[1] + py, b[2] + px, b[3] + py], fovScale);
}

function midgroundRect(kind, worldPanX, worldPanY, fovScale = 1) {
  if (kind === 7) return null;
  const px = worldPanX * 0.88;
  const py = worldPanY * 0.88;
  const b =
    kind === 2
      ? [0.1, 0.42, 0.38, 0.84]
      : kind === 6 || kind === 11
        ? [0.06, 0.44, 0.32, 0.86]
        : [0.7, 0.4, 0.97, 0.84];
  return pinholeProjRect([b[0] + px, b[1] + py, b[2] + px, b[3] + py], fovScale);
}

function neonRect(kind, worldPanX, worldPanY, fovScale = 1) {
  if (kind !== 6 && kind !== 11) return null;
  const px = worldPanX * 0.8;
  const py = worldPanY * 0.8;
  return pinholeProjRect([0.68 + px, 0.16 + py, 0.86 + px, 0.3 + py], fovScale);
}

// ---- Isotropic 4:3 viewfinder framing & fast optical blur ----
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

function quantizePlaneBlur(blurPx) {
  const b = clamp(Number.isFinite(blurPx) ? blurPx : 0, 0, 26);
  // Sub-JND Weber quantization (~6% delta-sigma/sigma, below the ~8% human blur-discrimination JND):
  // fine 0.1 px steps near focus, 0.25..0.5 px mid-defocus, 1.0 px in deep creamy bokeh.
  if (b < 0.62) return 0;
  if (b < 1.5) return Math.round(b * 10) * 0.1;
  if (b < 4.0) return Math.round(b * 4) * 0.25;
  if (b < 8.0) return Math.round(b * 2) * 0.5;
  return Math.round(b);
}

function drawBlurredPlane(targetCtx, w, h, blurPx, drawFn, sceneBounds = null) {
  const xf = activeSceneXf || { vw: w, vh: h, sw: w, sh: h, ox: 0, oy: 0 };
  const scale = xf.sw / 640;
  const r = clamp((Number.isFinite(blurPx) ? blurPx : 0) * scale, 0, 26 * scale);
  // Planes within sub-pixel CoC (< 0.62 device px, ~0.31 CSS px on 2x) draw direct at full crispness.
  if (r < 0.62) {
    targetCtx.save();
    targetCtx.setTransform(1, 0, 0, 1, xf.ox, xf.oy);
    targetCtx.filter = "none";
    drawFn(targetCtx);
    targetCtx.restore();
    return;
  }

  const vw = Math.max(1, Math.round(xf.vw));
  const vh = Math.max(1, Math.round(xf.vh));
  let vx0 = 0;
  let vy0 = 0;
  let vx1 = vw;
  let vy1 = vh;
  let rx0;
  let ry0;
  let rx1;
  let ry1;
  if (sceneBounds) {
    const spread = Math.ceil(r * 2.3) + 3;
    vx0 = Math.max(0, Math.floor(xf.ox + sceneBounds[0] - spread));
    vy0 = Math.max(0, Math.floor(xf.oy + sceneBounds[1] - spread));
    vx1 = Math.min(vw, Math.ceil(xf.ox + sceneBounds[2] + spread));
    vy1 = Math.min(vh, Math.ceil(xf.oy + sceneBounds[3] + spread));
    if (vx1 <= vx0 || vy1 <= vy0) return;
    const edgePad = Math.min(Math.ceil(36 * Math.max(1, scale)), Math.ceil(r * 1.6));
    rx0 = vx0 === 0 ? -edgePad : vx0;
    ry0 = vy0 === 0 ? -edgePad : vy0;
    rx1 = vx1 === vw ? vw + edgePad : vx1;
    ry1 = vy1 === vh ? vh + edgePad : vy1;
  } else {
    const pad = Math.min(Math.ceil(40 * Math.max(1, scale)), Math.ceil(r * 1.6));
    rx0 = -pad;
    ry0 = -pad;
    rx1 = vw + pad;
    ry1 = vh + pad;
  }

  // Band-limited multi-resolution Gaussian blur: downsample into a compact fixed-tier surface
  // (accounting for the bilinear resample kernel variance ~0.16/ds^2), apply exact residual
  // Gaussian blur, and upscale cleanly with zero per-plane backing-store reallocations.
  const rw = Math.max(1, rx1 - rx0);
  const rh = Math.max(1, ry1 - ry0);
  const maxTierDim = r >= 2.0 || (!sceneBounds && r >= 1.2) ? 224 : 304;
  const nyquistScale = clamp(1.2 / r, 0.095, 0.5);
  const ds = Math.min(nyquistScale, maxTierDim / Math.max(rw, rh));
  const sw = Math.max(2, Math.ceil(rw * ds));
  const sh = Math.max(2, Math.ceil(rh * ds));
  const dsX = sw / rw;
  const dsY = sh / rh;
  const rScaled = r * 0.5 * (dsX + dsY);
  const rs = Math.sqrt(Math.max(0, rScaled * rScaled - 0.16));
  const useFilter = rs >= 0.28;
  const mp = useFilter ? Math.ceil(rs * 2.3) + 2 : 2;
  const tw = sw + mp * 2;
  const th = sh + mp * 2;

  const tier = acquireBlurTier(tw, th);
  const sctx = tier.sctx;

  sctx.setTransform(1, 0, 0, 1, 0, 0);
  sctx.clearRect(0, 0, tw, th);
  sctx.save();
  sctx.beginPath();
  sctx.rect(mp, mp, sw, sh);
  sctx.clip();
  sctx.setTransform(dsX, 0, 0, dsY, mp + (xf.ox - rx0) * dsX, mp + (xf.oy - ry0) * dsY);
  drawFn(sctx);
  sctx.restore();

  let blitSource = tier.src;
  if (useFilter) {
    const dctx = tier.dctx;
    dctx.setTransform(1, 0, 0, 1, 0, 0);
    dctx.clearRect(0, 0, tw, th);
    dctx.save();
    dctx.filter = `blur(${rs.toFixed(2)}px)`;
    dctx.drawImage(tier.src, 0, 0, tw, th, 0, 0, tw, th);
    dctx.restore();
    blitSource = tier.dst;
  }

  const srcX = mp + (vx0 - rx0) * dsX;
  const srcY = mp + (vy0 - ry0) * dsY;
  const srcW = (vx1 - vx0) * dsX;
  const srcH = (vy1 - vy0) * dsY;
  targetCtx.save();
  targetCtx.setTransform(1, 0, 0, 1, 0, 0);
  targetCtx.filter = "none";
  targetCtx.imageSmoothingEnabled = true;
  targetCtx.drawImage(blitSource, srcX, srcY, srcW, srcH, vx0, vy0, vx1 - vx0, vy1 - vy0);
  targetCtx.restore();
}

// ---- Editorial viewfinder scene renderer (exact parity w/ sim/wasm/src/scene.rs) ----
function renderOpticalScene(buf, viewW, viewH, t, sOff) {
  ensureSize(buf, viewW, viewH);
  const ctx = getOpaqueCtx(buf);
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
  const hasOpt = t.length >= TELEM_OPTICS + 8 && t[TELEM_OPTICS] > 0.05;
  const fovScale = hasOpt
    ? clamp(t[TELEM_OPTICS], PINHOLE_FOV_SCALE_MIN, PINHOLE_FOV_SCALE_MAX)
    : 1.0;
  const fovKey = Math.round(fovScale * 1000);
  const panX = hasOpt ? t[TELEM_OPTICS + 6] : t[33];
  const panY = hasOpt ? t[TELEM_OPTICS + 7] : t[34];

  if (kind === 7) {
    drawBlurredPlane(ctx, w, h, subjBlur, (c) => {
      applyPinholeCanvasTransform(c, w, h, fovScale);
      const pad = worldBleedPad(w, h, fovScale);
      if (pattern === 0) {
        const slats = 26;
        const slatH = h / slats;
        const shiftY = panY * h * 0.85;
        const extra = Math.ceil(pad / Math.max(1, slatH)) + 2;
        for (let i = -extra; i <= slats + extra; i++) {
          const y0 = i * slatH + (shiftY % slatH);
          const g = c.createLinearGradient(0, y0, 0, y0 + slatH);
          g.addColorStop(0, rgbCss(toneRgb(234, 231, 224, gain, night)));
          g.addColorStop(0.56, rgbCss(toneRgb(204, 200, 192, gain, night)));
          g.addColorStop(0.62, rgbCss(toneRgb(62, 66, 74, gain, night)));
          g.addColorStop(1, rgbCss(toneRgb(82, 86, 94, gain, night)));
          c.fillStyle = g;
          c.fillRect(-pad, y0, w + pad * 2, slatH + 1);
        }
      } else if (pattern === 1) {
        const bars = 28;
        const barW = w / bars;
        const shiftX = panX * w * 0.85;
        const extra = Math.ceil(pad / Math.max(1, barW)) + 2;
        for (let i = -extra; i <= bars + extra; i++) {
          const x0 = i * barW + (shiftX % barW);
          const g = c.createLinearGradient(x0, 0, x0 + barW, 0);
          g.addColorStop(0, rgbCss(toneRgb(228, 223, 214, gain, night)));
          g.addColorStop(0.48, rgbCss(toneRgb(198, 192, 182, gain, night)));
          g.addColorStop(0.54, rgbCss(toneRgb(50, 54, 62, gain, night)));
          g.addColorStop(1, rgbCss(toneRgb(74, 78, 86, gain, night)));
          c.fillStyle = g;
          c.fillRect(x0, -pad, barW + 1, h + pad * 2);
        }
      } else {
        const g = c.createLinearGradient(-pad, -pad, w + pad, h + pad);
        g.addColorStop(0, rgbCss(toneRgb(176, 174, 169, gain, night)));
        g.addColorStop(1, rgbCss(toneRgb(171, 169, 164, gain, night)));
        c.fillStyle = g;
        c.fillRect(-pad, -pad, w + pad * 2, h + pad * 2);
      }
    });
  } else {
    // 1 + 2. Shared 4-slot LRU cached blurred static distant street + midground café + bokeh + grain
    //        (keyed by `fovKey` so focal-length / sensor-width changes re-project immediately).
    const mg = midgroundRect(kind, panX, panY, fovScale);
    const bgQuant = quantizePlaneBlur(bgBlur);
    const midQuant = mg ? quantizePlaneBlur(midBlur) : -1;
    const minBgBlur = mg ? Math.min(bgQuant, midQuant) : bgQuant;
    const panQuant = Math.max(50, Math.round(1000 / (1 + minBgBlur * 1.4)));
    const bgKey = `${viewW}x${viewH}|${kind}|F${fovKey}|${Math.round(ev * 10)}|${Math.round(panX * panQuant)}|${Math.round(panY * panQuant)}|${bgQuant.toFixed(2)}|${midQuant.toFixed(2)}`;
    const { slot: bgSlot, hit: bgHit } = acquireLayerCache(bgCachePool, bgKey);
    // When both background and midground are blurred (>= 1.5 px), cache at half linear resolution
    // (4x smaller: fits in L3 cache, 4x faster on depth-rack misses, identical band-limited bokeh).
    const bgHalf = bgQuant >= 1.5 && (midQuant < 0 || midQuant >= 1.5);
    const bgW = bgHalf ? Math.max(2, Math.round(viewW * 0.5)) : viewW;
    const bgH = bgHalf ? Math.max(2, Math.round(viewH * 0.5)) : viewH;
    if (!bgHit || bgSlot.canvas.width !== bgW || bgSlot.canvas.height !== bgH) {
      ensureSize(bgSlot.canvas, bgW, bgH);
      const bctx = bgSlot.ctx;
      const savedBgXf = activeSceneXf;
      const bScaleX = bgW / viewW;
      const bScaleY = bgH / viewH;
      const bw = w * bScaleX;
      const bh = h * bScaleY;
      activeSceneXf = {
        vw: bgW,
        vh: bgH,
        sw: bw,
        sh: bh,
        ox: xf.ox * bScaleX,
        oy: xf.oy * bScaleY,
      };
      {
        const w = bw;
        const h = bh;

      // 1. Distant sky, limestone street facades & cobblestone plane (bgBlur, 1:1 pinhole FoV).
      drawBlurredPlane(bctx, w, h, bgQuant, (c) => {
      applyPinholeCanvasTransform(c, w, h, fovScale);
      const bpx = panX * 0.8 * w;
      const bpy = panY * 0.8 * h;
      const pad = worldBleedPad(w, h, fovScale);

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

      // Full-bleed architectural wings with fixed-pitch window bays (extends seamlessly across
      // wide-angle 24 mm & custom 10–14 mm FoV with zero stretched windows or uncovered edges,
      // and compresses authentically on 35/40/50/64/85+ mm telephoto lenses).
      const drawWing = (x0, x1, innerEdge, growDir, baseRgb) => {
        const ww = x1 - x0;
        if (ww <= 1) return;
        const wy = -pad;
        const wh = 0.82 * h + bpy + pad;
        c.fillStyle = rgbCss(toneRgb(baseRgb[0], baseRgb[1], baseRgb[2], gain, night));
        c.fillRect(x0, wy, ww, wh);
        c.fillStyle = rgbCss(
          toneRgb(baseRgb[0] - 22, baseRgb[1] - 20, baseRgb[2] - 18, gain, night)
        );
        const minRow = Math.min(-1, -Math.ceil(pad / Math.max(1, 0.19 * h)));
        for (let r = minRow; r < 4; r++) {
          const fy = (-0.01 + (r + 1) * 0.195) * h + bpy;
          if (fy > -pad && fy < 0.81 * h + bpy) {
            c.fillRect(x0, fy, ww, Math.max(2, h * 0.008));
          }
        }
        const bayPitch = 0.104 * w;
        const rw = 0.062 * w;
        const rh = h * 0.115;
        const maxCols = Math.max(3, Math.ceil((ww + bayPitch) / Math.max(1, bayPitch)));
        for (let r = minRow; r < 4; r++) {
          const ry = (0.05 + r * 0.19) * h + bpy;
          if (ry + rh < -pad || ry > 0.81 * h + bpy) continue;
          for (let k = 0; k < maxCols; k++) {
            const rx =
              growDir < 0
                ? innerEdge - 0.042 * w - rw - k * bayPitch
                : innerEdge + 0.042 * w + k * bayPitch;
            if (rx + rw < x0 + 2 || rx > x1 - 2) continue;
            const lit = night > 0.42 && (((r + 8) * 3 + k) % 4 === 1);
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
      drawWing(-pad, 0.35 * w + bpx, 0.35 * w + bpx, -1, [132, 138, 145]);
      drawWing(0.67 * w + bpx, w + pad, 0.67 * w + bpx, 1, [126, 133, 141]);

      const py0 = 0.82 * h + bpy;
      const road = c.createLinearGradient(0, py0, 0, h + pad);
      road.addColorStop(0, rgbCss(toneRgb(126, 123, 118, gain, night)));
      road.addColorStop(1, rgbCss(toneRgb(92, 90, 87, gain, night)));
      c.fillStyle = road;
      c.fillRect(-pad, py0, w + pad * 2, h - py0 + pad);
      c.fillStyle = rgbCss(toneRgb(154, 150, 143, gain, night), 0.55);
      c.fillRect(-pad, py0, w + pad * 2, Math.max(2, h * 0.006));

      // DimBarAndNight ONLY (kind === 6): warm backlit bistro sign & evening streetlamp bokeh.
      const nr = neonRect(kind, panX, panY);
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

      if (kind === 11) {
        // Exact 1:1 parity with `CAFE_BOKEH_LIGHTS` (pan * 0.80, background plane, disjoint y <= 0.34
        // above midground [0.44..0.86]) in `scene.rs`, fused into the single background blur pass.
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
      }
    });

      // 2. Midground café storefront & spruce-green striped awning (midBlur, 1:1 pinhole FoV).
      if (mg && mg[2] > -0.08 && mg[0] < 1.08 && mg[3] > -0.08 && mg[1] < 1.08) {
        const mgBounds = [mg[0] * w - 4, mg[1] * h - 4, mg[2] * w + 4, mg[3] * h + 4];
        drawBlurredPlane(
          bctx,
          w,
          h,
          midQuant,
          (c) => {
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
          },
          mgBounds
        );
      }
      }
      activeSceneXf = savedBgXf;
      bgSlot.key = bgKey;
    }
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(bgSlot.canvas, 0, 0, viewW, viewH);
    ctx.restore();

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

      const torsoBounds = [
        Math.min(tx, fcx - fw * 0.4) - 4,
        Math.min(ty, fy + fh * 0.78) - 4,
        Math.max(tx + tw, fcx + fw * 0.4) + 4,
        ty + th + 4,
      ];
      const drawTorsoShapes = (c) => {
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
        // Batch all herringbone twill strokes into one path (skip when blurred out by CoC).
        if (torsoBlur < 2.2) {
          c.strokeStyle = `rgba(255,245,235,${(0.065 * clamp(gain, 0.3, 1)).toFixed(3)})`;
          c.lineWidth = 1;
          const step = Math.max(5, Math.round(tw * 0.045));
          c.beginPath();
          for (let x = tx; x < tx + tw; x += step) {
            c.moveTo(x, ty);
            c.lineTo(x - th * 0.12, ty + th);
          }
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
      };

      const drawHeadShapes = (c) => {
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

        if (headBlur < 3.0) {
          c.strokeStyle = sc(pal.hairStrand[0], pal.hairStrand[1], pal.hairStrand[2]);
          c.lineWidth = Math.max(1, rx * 0.024);
          c.beginPath();
          for (let k = -3; k <= 3; k++) {
            const hx = fcx + k * rx * 0.11;
            const hy = fcy - ry * 0.44;
            const hr = rx * 0.42;
            c.moveTo(hx + Math.cos(Math.PI * 1.15) * hr, hy + Math.sin(Math.PI * 1.15) * hr);
            c.arc(hx, hy, hr, Math.PI * 1.15, Math.PI * 1.78);
          }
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
      };

      const headBounds = [
        fx - fw * 0.16 - 4,
        fy - fh * 0.18 - 4,
        fx + fw * 1.16 + 4,
        fy + fh * 1.08 + 4,
      ];
      // Merge torso + head into one blur pass when their CoC difference is sub-JND (< 0.42 px);
      // preserve separate optical planes when ultra-shallow focus separates eye from shoulder.
      if (Math.abs((headBlur || 0) - (torsoBlur || 0)) < 0.42) {
        const figBounds = [
          Math.min(torsoBounds[0], headBounds[0]),
          Math.min(torsoBounds[1], headBounds[1]),
          Math.max(torsoBounds[2], headBounds[2]),
          Math.max(torsoBounds[3], headBounds[3]),
        ];
        drawBlurredPlane(
          ctx,
          w,
          h,
          headBlur,
          (c) => {
            drawTorsoShapes(c);
            drawHeadShapes(c);
          },
          figBounds
        );
      } else {
        drawBlurredPlane(ctx, w, h, torsoBlur, drawTorsoShapes, torsoBounds);
        drawBlurredPlane(ctx, w, h, headBlur, drawHeadShapes, headBounds);
      }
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
      const gfx = t[20] * w;
      const gfy = t[21] * h;
      const gfw = t[22] * w;
      const gfh = t[23] * h;
      const glassBounds = [
        gfx - gfw * 0.1 - 4,
        gfy + gfh * 0.18 - 4,
        gfx + gfw * 1.1 + 4,
        gfy + gfh * 0.72 + 4,
      ];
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
      }, glassBounds);
    };
    people.sort((p, q) => q.dist - p.dist);
    for (const p of people) {
      drawPortraitFigure(p.face, p.torso, p.headBlur, p.torsoBlur, p.pal);
      if (p.pal !== SECONDARY_PORTRAIT_PALETTE && (obsBits & 1) !== 0) {
        drawPrimaryGlasses();
      }
    }

    // 4. Near-foreground café bistro table & ceramic espresso cup (fgBlur, 1:1 pinhole FoV, cached).
    const fg = foregroundRect(kind, panX, panY, fovScale);
    if (fg && fg[2] > -0.08 && fg[0] < 1.08 && fg[3] > -0.08 && fg[1] < 1.08) {
      const fgQuant = quantizePlaneBlur(fgBlur);
      const fgBounds = [fg[0] * w - 6, fg[1] * h - 6, fg[2] * w + 6, fg[3] * h + h * 0.12 + 6];
      const drawFgCup = (c) => {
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
      };
      if (fgQuant >= 0.62) {
        const fgScale = w / 640;
        const spread = Math.ceil(Math.min(26 * fgScale, fgQuant * fgScale) * 2.3) + 4;
        const cvx0 = Math.max(0, Math.floor(xf.ox + fgBounds[0] - spread));
        const cvy0 = Math.max(0, Math.floor(xf.oy + fgBounds[1] - spread));
        const cvx1 = Math.min(viewW, Math.ceil(xf.ox + fgBounds[2] + spread));
        const cvy1 = Math.min(viewH, Math.ceil(xf.oy + fgBounds[3] + spread));
        if (cvx1 > cvx0 && cvy1 > cvy0) {
          const cvw = Math.max(2, cvx1 - cvx0);
          const cvh = Math.max(2, cvy1 - cvy0);
          const fgPanQ = Math.max(50, Math.round(1000 / (1 + fgQuant * 1.4)));
          const fgKey = `${viewW}x${viewH}|${kind}|F${fovKey}|${Math.round(ev * 10)}|${Math.round(panX * fgPanQ)}|${Math.round(panY * fgPanQ)}|${fgQuant.toFixed(2)}`;
          const { slot: cSlot, hit: cHit } = acquireLayerCache(fgCupCachePool, fgKey);
          if (!cHit || cSlot.canvas.width !== cvw || cSlot.canvas.height !== cvh) {
            ensureSize(cSlot.canvas, cvw, cvh);
            cSlot.vx0 = cvx0;
            cSlot.vy0 = cvy0;
            cSlot.ctx.setTransform(1, 0, 0, 1, 0, 0);
            cSlot.ctx.clearRect(0, 0, cvw, cvh);
            const savedXf = activeSceneXf;
            activeSceneXf = { vw: cvw, vh: cvh, sw: w, sh: h, ox: xf.ox - cvx0, oy: xf.oy - cvy0 };
            drawBlurredPlane(cSlot.ctx, w, h, fgQuant, drawFgCup, fgBounds);
            activeSceneXf = savedXf;
            cSlot.key = fgKey;
          }
          ctx.save();
          ctx.setTransform(1, 0, 0, 1, 0, 0);
          ctx.drawImage(cSlot.canvas, cSlot.vx0, cSlot.vy0);
          ctx.restore();
        }
      } else {
        drawBlurredPlane(ctx, w, h, fgQuant, drawFgCup, fgBounds);
      }
    }
  }

  // 5. Foreground obstacles — exact bitmask parity with scene.rs:
  //    1 = Glasses (drawn in subject depth order above), 2 = Chain Fence, 4 = Branches,
  //    8 = Window Glare, 16 = Passing Pole / Stone Pillar.
  if ((obsBits & 4) !== 0) {
    const brNorm = pinholeProjRect(
      [-0.04 + panX * 1.15, 0.06 + panY * 1.15, 1.04 + panX * 1.15, 0.28 + panY * 1.15],
      fovScale
    );
    const branchBounds = [
      Math.min(0, brNorm[0] * w),
      brNorm[1] * h,
      Math.max(w, brNorm[2] * w),
      brNorm[3] * h,
    ];
    drawBlurredPlane(ctx, w, h, branchBlur, (c) => {
      applyPinholeCanvasTransform(c, w, h, fovScale);
      const pad = worldBleedPad(w, h, fovScale);
      const bx = panX * 1.15 * w;
      const by = panY * 1.15 * h;
      c.strokeStyle = rgbCss(toneRgb(54, 68, 46, gain, night));
      c.lineWidth = Math.max(3, w * 0.006);
      c.lineCap = "round";
      c.beginPath();
      c.moveTo(-pad + bx, h * 0.14 + by);
      c.quadraticCurveTo(w * 0.24 + bx, h * 0.24 + by, w * 0.46 + bx, h * 0.19 + by);
      c.moveTo(w + pad + bx, h * 0.1 + by);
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
    }, branchBounds);
  }

  if ((obsBits & 2) !== 0) {
    const fQuant = quantizePlaneBlur(fenceBlur);
    const fPanQ = Math.max(80, Math.round(1200 / (1 + fQuant * 1.1)));
    const fKey = `${viewW}x${viewH}|F${fovKey}|${Math.round(ev * 20)}|${Math.round(panX * fPanQ)}|${Math.round(panY * fPanQ)}|${fQuant}`;
    const { slot: fSlot, hit: fHit } = acquireLayerCache(fenceCachePool, fKey);
    if (!fHit || fSlot.canvas.width !== viewW || fSlot.canvas.height !== viewH) {
      ensureSize(fSlot.canvas, viewW, viewH);
      const fctx = fSlot.ctx;
      fctx.setTransform(1, 0, 0, 1, 0, 0);
      fctx.clearRect(0, 0, viewW, viewH);
      drawBlurredPlane(fctx, w, h, fQuant, (c) => {
        applyPinholeCanvasTransform(c, w, h, fovScale);
        const pad = worldBleedPad(w, h, fovScale);
        const fxShift = panX * 1.35 * w;
        const fyShift = panY * 1.35 * h;
        const pitch = Math.max(26, w * 0.082);
        const spanH = h + pad * 2;
        const runX = spanH * 0.82;
        c.strokeStyle = rgbCss(toneRgb(186, 192, 198, gain, night), 0.78);
        c.lineWidth = Math.max(1.6, w * 0.003);
        c.beginPath();
        for (let x = -pad - runX - pitch; x < w + pad + runX + pitch; x += pitch) {
          const xs = x + (fxShift % pitch);
          const y0 = -pad + (fyShift % pitch);
          const y1 = h + pad + (fyShift % pitch);
          c.moveTo(xs, y0);
          c.lineTo(xs + runX, y1);
          c.moveTo(xs + runX, y0);
          c.lineTo(xs, y1);
        }
        c.stroke();
      });
      fSlot.key = fKey;
    }
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(fSlot.canvas, 0, 0);
    ctx.restore();
  }

  if ((obsBits & 8) !== 0) {
    drawBlurredPlane(ctx, w, h, glareBlur, (c) => {
      applyPinholeCanvasTransform(c, w, h, fovScale);
      const pad = worldBleedPad(w, h, fovScale);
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
      c.fillRect(-pad, -pad, w + pad * 2, h + pad * 2);
    });
  }

  if ((obsBits & 16) !== 0 && t[29] > 0.001) {
    const px = t[28] * w;
    const phw = t[29] * w;
    if (px + phw > -20 && px - phw < w + 20) {
      const pQuant = quantizePlaneBlur(poleBlur);
      const poleBounds = [px - phw - 4, -20, px + phw + 4, h + 20];
      const drawPoleShapes = (c) => {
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
          c.beginPath();
          for (const u of [-0.52, 0, 0.52]) {
            c.moveTo(px + u * phw, -16);
            c.lineTo(px + u * phw, h + 32);
          }
          c.stroke();
        } else {
          pg.addColorStop(0, rgbCss(toneRgb(48, 52, 58, gain, night)));
          pg.addColorStop(0.35, rgbCss(toneRgb(92, 98, 106, gain, night)));
          pg.addColorStop(1, rgbCss(toneRgb(38, 42, 48, gain, night)));
          c.fillStyle = pg;
          c.fillRect(px - phw, -16, phw * 2, h + 32);
        }
      };
      if (kind === 8 && pQuant >= 0.62) {
        const pScale = w / 640;
        const spread = Math.ceil(Math.min(26 * pScale, pQuant * pScale) * 2.3) + 4;
        const pvx0 = Math.max(0, Math.floor(xf.ox + px - phw - spread));
        const pvx1 = Math.min(viewW, Math.ceil(xf.ox + px + phw + spread));
        const pvw = Math.max(2, pvx1 - pvx0);
        const pKey = `${viewW}x${viewH}|${Math.round(ev * 10)}|${Math.round(t[28] * 400)}|${Math.round(t[29] * 400)}|${pQuant.toFixed(2)}`;
        const { slot: pSlot, hit: pHit } = acquireLayerCache(pillarCachePool, pKey);
        if (!pHit || pSlot.canvas.width !== pvw || pSlot.canvas.height !== viewH) {
          ensureSize(pSlot.canvas, pvw, viewH);
          pSlot.vx0 = pvx0;
          const pctx = pSlot.ctx;
          pctx.setTransform(1, 0, 0, 1, 0, 0);
          pctx.clearRect(0, 0, pvw, viewH);
          const savedXf = activeSceneXf;
          activeSceneXf = { vw: pvw, vh: viewH, sw: w, sh: h, ox: xf.ox - pvx0, oy: xf.oy };
          drawBlurredPlane(pctx, w, h, pQuant, drawPoleShapes, poleBounds);
          activeSceneXf = savedXf;
          pSlot.key = pKey;
        }
        ctx.save();
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.drawImage(pSlot.canvas, pSlot.vx0, 0);
        ctx.restore();
      } else {
        drawBlurredPlane(ctx, w, h, pQuant, drawPoleShapes, poleBounds);
      }
    }
  }

  // 6. Continuous bright-sun lift (ev > 13); low-light grain & natural optical vignette are
  //    composited at zero per-frame 2D draw cost by pre-baked `.vf-grain` and `.vf-frame::after`.
  activeSceneXf = null;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  if (ev > 13.0) {
    const lift = clamp((ev - 13.0) / 8.5, 0, 0.22);
    ctx.fillStyle = `rgba(255, 252, 244, ${lift.toFixed(3)})`;
    ctx.fillRect(0, 0, viewW, viewH);
  }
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
  const faceRect =
    kind !== 7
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
  const caps = effectiveHardwareCaps(t);
  const presetIdx = side === 0 ? state.presetA : state.presetB;
  const prefix =
    tier === "full"
      ? `${sideLetter} · ${presetPillLabel(presetIdx, caps)}`
      : tier === "medium"
        ? `${sideLetter} · ${presetCompactLabel(presetIdx, caps)}`
        : sideLetter;

  if (refused) {
    return tier === "full"
      ? `${prefix} · ${binfo.word} · ID — · Settle —`
      : `${prefix} · ${binfo.word} · —`;
  }
  if (code === 0 && !hasSettle) {
    if (hasId) {
      return tier === "full"
        ? `${prefix} · ID ${fmtMs(idMs)} · Ready`
        : `${prefix} · ID ${fmtMsCompact(idMs, true)} · Ready`;
    }
    return `${prefix} · Ready · ${fmtDist(t[sOff])}`;
  }
  if (!hasSettle) {
    const liveWord = code === 1 ? "Focusing…" : code === 6 ? "Holding…" : "Settle —";
    if (hasId) {
      return tier === "full"
        ? `${prefix} · ID ${fmtMs(idMs)} · ${liveWord}`
        : `${prefix} · ID ${fmtMsCompact(idMs, false)} · ${liveWord}`;
    }
    return `${prefix} · ID — · ${liveWord}`;
  }

  // Physical settle latched (`settle_ms >= id_ms` whenever `id_ms` is present).
  if (tier !== "full") {
    const idPart = hasId ? fmtMsCompact(idMs, false) : "—";
    const stPart = fmtMsCompact(settleMs, true);
    const shortStatus =
      tier === "medium" && binfo.word === "Missed"
        ? "Missed · "
        : tier === "medium" && binfo.word === "Snap"
          ? "Snap · "
          : "";
    return `${prefix} · ${shortStatus}ID ${idPart} · ${tier === "medium" && shortStatus ? stPart : `Settle ${stPart}`}`;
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

function fmtRelockMs(ms, compact = false) {
  if (ms === null || ms === undefined || !Number.isFinite(ms) || ms < 0) return "—";
  if (ms < 0.05) return compact ? "0ms" : "0\u00a0ms";
  const s = compact ? fmtMsCompact(ms, true) : fmtMs(ms);
  return compact ? s : s.replace(/ (ms|s)$/, "\u00a0$1");
}

// Rounds tracking Held/Sharp % without ever rounding a sub-100% run with >= 1 drop/swap up to "100%".
function fmtTrackPct(pct, drops = 0, swaps = 0) {
  if (pct === null || pct === undefined || !Number.isFinite(pct) || pct < 0) return "—";
  const c = clamp(pct, 0, 100);
  const r = Math.round(c);
  return `${(drops > 0 || swaps > 0) && c < 100 ? Math.min(99, r) : r}%`;
}

function updateOneTrackingHud(hudEl, t, sOff, compact, isSplitPair) {
  const visN = Math.round(Math.max(0, t[sOff + 117] || 0));
  const held = t[sOff + 111];
  const sharp = t[sOff + 112];
  const drops = Math.round(Math.max(0, t[sOff + 113] || 0));
  const swaps = Math.round(Math.max(0, t[sOff + 114] || 0));
  const relockCount = Math.round(Math.max(0, t[sOff + 118] || 0));
  const lastRelock = t[sOff + 109];
  const meanRelock = t[sOff + 110];
  const pendingMs = t[sOff + 125];
  const inLoss = (t[sOff + 127] || 0) >= 0.5;
  const errCm = t[sOff + 115];

  const heldStr = visN > 0 ? fmtTrackPct(held, drops, swaps) : "—";
  const sharpStr = visN > 0 ? fmtTrackPct(sharp, drops, swaps) : "—";
  const errStr = fmtCm(errCm, compact);

  // Coherent ground-truth Re-lock readout: strictly `—` when `drops === 0 && swaps === 0`;
  // live unresolved elapsed / `Lost` while a drop is active; completed ms once re-settled.
  let relockStr = "—";
  let relockTone = "";
  if (drops > 0 || swaps > 0) {
    if (inLoss) {
      if (Number.isFinite(pendingMs) && pendingMs >= 1000) {
        relockStr = "Lost";
        relockTone = "is-bad";
      } else if (Number.isFinite(pendingMs) && pendingMs > 0) {
        relockStr = `${fmtRelockMs(pendingMs, compact)}…`;
        relockTone = pendingMs <= 500 ? "is-warn" : "is-bad";
      } else {
        relockStr = "Lost";
        relockTone = "is-warn";
      }
    } else if (relockCount > 0) {
      const doneMs =
        Number.isFinite(lastRelock) && lastRelock >= 0 ? lastRelock : meanRelock;
      if (Number.isFinite(doneMs) && doneMs >= 0) {
        relockStr = fmtRelockMs(doneMs, compact);
        relockTone = doneMs <= 180 ? "is-good" : doneMs <= 500 ? "is-warn" : "is-bad";
      }
    }
  }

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
  const errTone =
    !Number.isFinite(errCm) || errCm < 0
      ? ""
      : errCm <= 25
        ? ""
        : errCm <= 65
          ? "is-warn"
          : "is-bad";

  const layoutMode = compact ? "compact" : "wide";
  hudEl.classList.toggle("is-split-pair", isSplitPair);
  const sig = `${layoutMode}|${heldStr}|${sharpStr}|${drops}|${swaps}|${relockStr}|${errStr}|${heldTone}|${sharpTone}|${dropTone}|${swapTone}|${relockTone}|${errTone}`;
  if (hudEl.dataset.sig === sig) return;
  hudEl.dataset.sig = sig;

  // Reuse persistent value spans in place (zero per-frame DOM node creation or layout churn).
  const values = [
    [heldStr, heldTone],
    [sharpStr, sharpTone],
    [String(drops), dropTone],
    [String(swaps), swapTone],
    [relockStr, relockTone],
    [errStr, errTone],
  ];
  let refs = hudEl._valRefs;
  if (!refs || hudEl.dataset.layout !== layoutMode) {
    hudEl.dataset.layout = layoutMode;
    const items = [
      makeHudItem("Held", heldStr, heldTone),
      makeHudItem("Sharp", sharpStr, sharpTone),
      makeHudItem("Drops", String(drops), dropTone),
      makeHudItem("Swaps", String(swaps), swapTone),
      makeHudItem("Re-lock", relockStr, relockTone),
      makeHudItem("Err", errStr, errTone),
    ];
    refs = items.map((it) => it.lastChild);
    hudEl._valRefs = refs;
    if (compact) {
      hudEl.replaceChildren(
        makeHudRow([items[0], items[1]]),
        makeHudRow([items[2], items[3]]),
        makeHudRow([items[4], items[5]])
      );
    } else {
      hudEl.replaceChildren(
        makeHudRow([items[0], items[1], items[4]]),
        makeHudRow([items[2], items[3], items[5]])
      );
    }
    return;
  }
  for (let i = 0; i < 6; i++) {
    const [txt, tone] = values[i];
    const span = refs[i];
    if (span.textContent !== txt) span.textContent = txt;
    const cls = tone ? `vf-hud-v ${tone}` : "vf-hud-v";
    if (span.className !== cls) span.className = cls;
  }
}

function isStackedDualLayout() {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  return vw <= 1024 && vh > vw;
}

function syncViewfinderHuds(t) {
  const aOff = TELEM_GLOBAL;
  const bOff = TELEM_GLOBAL + TELEM_SYS;
  const showTrack = isTrackingHudVisible();
  const vw = window.innerWidth;
  dom.shell.dataset.trackHud = showTrack ? "on" : "off";

  if (state.viewMode === "dual") {
    const paneW = isStackedDualLayout() ? vw - 16 : (vw - 32) * 0.5;
    const dualTier = paneW >= 520 ? "full" : paneW >= 290 ? "medium" : "compact";
    const dualCompact = paneW < 340;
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

  // Interactive Split-Curtain mode (1 tap from top bar or V).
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

// ---- Cached isotropic canvas metrics + dirty-keyed full-frame A/B & sub-ms split compositor ----
function setText(el, str) {
  if (el && el.textContent !== str) el.textContent = str;
}

function setHidden(el, flag) {
  const b = Boolean(flag);
  if (el && el.hidden !== b) el.hidden = b;
}

function setAttr(el, name, val) {
  if (el && el.getAttribute(name) !== val) el.setAttribute(name, val);
}

function measureCanvasGeom(canvas, maxDim = 1280) {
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
  const entry = {
    left: rect.left,
    top: rect.top,
    cssW,
    cssH,
    w,
    h,
    dpr: w / cssW,
    rawDpr,
    valid: rect.width >= 2 && rect.height >= 2,
  };
  if (entry.valid) canvasGeomCache.set(canvas, entry);
  return entry;
}

function syncCanvasSize(canvas, maxDim = 1280) {
  const rawDpr = Math.min(Math.max(1, window.devicePixelRatio || 1), 2);
  const cached = canvasGeomCache.get(canvas);
  if (cached && cached.valid && cached.rawDpr === rawDpr) {
    if (canvas.width !== cached.w || canvas.height !== cached.h) {
      canvas.width = cached.w;
      canvas.height = cached.h;
    }
    return cached;
  }
  return measureCanvasGeom(canvas, maxDim);
}

function qf(v, mult) {
  return Number.isFinite(v) ? Math.round(v * mult) : 0;
}

function buildSceneDirtyKey(w, h, t, sOff) {
  const kind = Math.round(t[40]);
  const pattern = Math.round(t[41]);
  const obsBits = Math.round(t[30]);
  const ev = t[2];
  const isDyn = Boolean(SCENES[kind]?.dynamic);
  const isSettledStill = !isDyn && !state.panning && Math.round(t[sOff + 18]) !== 1;
  // Filter out < 0.35 px idle gyro noise on locked still scenes so they do 0 redraws, while
  // tracking every sub-pixel motion on live dynamic scenes, active focus racks, and manual pans.
  const posQ = isSettledStill ? 180 : 1200;
  const hasSec = t[48] > 0.5 && t[52] > 0.01;
  const secPart = hasSec
    ? `${qf(t[49], 200)},${qf(t[50], posQ)},${qf(t[51], posQ)},${qf(t[52], posQ)},${qf(t[53], posQ)},${qf(t[54], posQ)},${qf(t[55], posQ)},${qf(t[56], posQ)},${qf(t[57], posQ)},${quantizePlaneBlur(t[sOff + 119])},${quantizePlaneBlur(t[sOff + 120])}`
    : "";
  const fovScale = t.length >= TELEM_OPTICS + 1 && t[TELEM_OPTICS] > 0.05 ? t[TELEM_OPTICS] : 1;
  return `S|${w}x${h}|${kind}|F${qf(fovScale, 1000)}|${pattern}|${obsBits}|${qf(ev, 20)}|${qf(t[33], posQ)}|${qf(t[34], posQ)}|${qf(t[8], 200)}|${qf(t[20], posQ)},${qf(t[21], posQ)},${qf(t[22], posQ)},${qf(t[23], posQ)},${qf(t[24], posQ)},${qf(t[25], posQ)},${qf(t[26], posQ)},${qf(t[27], posQ)}|${qf(t[28], posQ)},${qf(t[29], posQ)}|${quantizePlaneBlur(t[sOff + 6])},${quantizePlaneBlur(t[sOff + 7])},${quantizePlaneBlur(t[sOff + 8])},${quantizePlaneBlur(t[sOff + 9])},${quantizePlaneBlur(t[sOff + 10])},${quantizePlaneBlur(t[sOff + 11])},${quantizePlaneBlur(t[sOff + 12])},${quantizePlaneBlur(t[sOff + 13])},${quantizePlaneBlur(t[sOff + 14])},${quantizePlaneBlur(t[sOff + 104])}|${secPart}`;
}

function maskHash(side) {
  const m = maskView();
  const base = side === 0 ? 0 : 512;
  let h = 2166136261;
  for (let i = 0; i < 512; i += 4) {
    h = Math.imul(h ^ m[base + i], 16777619);
  }
  return h >>> 0;
}

function buildFrameDirtyKey(sceneKey, dpr, side, t, sOff) {
  const tapAge = performance.now() - state.tapPulseMs;
  const tapBucket = tapAge >= 0 && tapAge < 560 ? Math.round(tapAge * 0.5) : -1;
  let ovExtra = "";
  if (state.overlay === "mask") {
    ovExtra = `M${maskHash(side)},${qf(t[sOff + 58], 200)},${qf(t[sOff + 59], 200)}`;
  } else if (state.overlay === "tracker") {
    ovExtra = `T${qf(t[sOff + 44], 1000)},${qf(t[sOff + 45], 1000)},${qf(t[sOff + 46], 1000)},${qf(t[sOff + 47], 1000)},${Math.round(t[sOff + 48])},${qf(t[sOff + 51], 200)},${qf(t[sOff + 53], 200)},${qf(t[sOff + 54], 200)}`;
  } else if (state.overlay === "phase") {
    ovExtra = `P${qf(t[4], 500)},${qf(t[5], 500)},${qf(t[6], 500)},${qf(t[7], 500)},${qf(t[sOff + 20], 2)},${qf(t[sOff + 22], 2)},${qf(t[sOff + 23], 2)},${Math.round(t[sOff + 26])},${Math.round(t[sOff + 27])},${Math.round(t[sOff + 69])},${qf(t[sOff + 73], 100)}`;
  } else if (state.overlay === "curve") {
    ovExtra = `V${state.cameraIdx},${qf(t[sOff], 100)},${qf(t[sOff + 1], 2)},${qf(t[sOff + 15], 100)},${qf(t[sOff + 16], 100)},${qf(t[sOff + 80], 2)},${qf(t[sOff + 81], 2)},${qf(t[sOff + 82], 200)},${qf(t[sOff + 89], 2)},${Math.round(t[sOff + 91] || 0)}`;
  }
  const kind = Math.round(t[40]);
  const boxQ =
    !SCENES[kind]?.dynamic && !state.panning && Math.round(t[sOff + 18]) !== 1
      ? 180
      : 1200;
  return `${sceneKey}#${qf(dpr, 100)}|${state.modeIdx}|${state.overlay}|${isTrackingHudVisible() ? 1 : 0}|${Math.round(t[39])}|${qf(t[42], 2)},${qf(t[43], boxQ)},${qf(t[44], boxQ)}|${Math.round(t[sOff + 18])},${qf(t[sOff + 107], 4)},${Math.round(t[sOff + 49])},${Math.round(t[sOff + 50])}|${qf(t[sOff + 36], boxQ)},${qf(t[sOff + 37], boxQ)},${qf(t[sOff + 38], boxQ)},${qf(t[sOff + 39], boxQ)},${qf(t[sOff + 40], boxQ)},${qf(t[sOff + 41], boxQ)},${qf(t[sOff + 42], boxQ)},${qf(t[sOff + 43], boxQ)}|${tapBucket}|${ovExtra}`;
}

function updateSideFrameBuffer(side, w, h, dpr, t) {
  const isA = side === 0;
  const sOff = isA ? TELEM_GLOBAL : TELEM_GLOBAL + TELEM_SYS;
  const frameBuf = isA ? frameBufA : frameBufB;
  const prevFrameKey = isA ? renderCache.frameKeyA : renderCache.frameKeyB;
  const sKey = buildSceneDirtyKey(w, h, t, sOff);
  const fKey = buildFrameDirtyKey(sKey, dpr, side, t, sOff);
  if (fKey === prevFrameKey && frameBuf.width === w && frameBuf.height === h) {
    return { frameBuf, changed: false };
  }

  // Render scene directly into `frameBuf` when focus peaking is off (eliminates two full-frame
  // intermediate blits per tick); keep cached `sceneBuf` when peaking samples clean optical edges.
  ensureSize(frameBuf, w, h);
  const fctx = isA ? frameCtxA : frameCtxB;
  if (state.overlay === "peaking") {
    const sceneBuf = isA ? sceneBufA : sceneBufB;
    const prevSceneKey = isA ? renderCache.sceneKeyA : renderCache.sceneKeyB;
    if (sKey !== prevSceneKey || sceneBuf.width !== w || sceneBuf.height !== h) {
      if (!isA && sKey === renderCache.sceneKeyA && sceneBufA.width === w && sceneBufA.height === h) {
        ensureSize(sceneBuf, w, h);
        getOpaqueCtx(sceneBuf).drawImage(sceneBufA, 0, 0);
      } else {
        renderOpticalScene(sceneBuf, w, h, t, sOff);
      }
      if (isA) renderCache.sceneKeyA = sKey;
      else renderCache.sceneKeyB = sKey;
    }
    fctx.setTransform(1, 0, 0, 1, 0, 0);
    fctx.drawImage(sceneBuf, 0, 0);
    drawActiveOverlay(fctx, sceneBuf, w, h, dpr, t, sOff, side);
  } else {
    // When both systems share identical optical plane blurs (e.g. settled static scene in Split view),
    // blit A's freshly rendered scene straight into B before drawing A's overlay/reticle.
    if (
      !isA &&
      renderCache.prefilledSceneKeyB === sKey &&
      frameBufB.width === w &&
      frameBufB.height === h
    ) {
      renderCache.prefilledSceneKeyB = "";
      renderCache.sceneKeyB = sKey;
    } else {
      renderOpticalScene(frameBuf, w, h, t, sOff);
      if (isA) {
        renderCache.sceneKeyA = sKey;
        const shareNext =
          state.viewMode === "split" &&
          sKey === buildSceneDirtyKey(w, h, t, TELEM_GLOBAL + TELEM_SYS);
        if (shareNext) {
          ensureSize(frameBufB, w, h);
          frameCtxB.setTransform(1, 0, 0, 1, 0, 0);
          frameCtxB.drawImage(frameBufA, 0, 0);
          renderCache.prefilledSceneKeyB = sKey;
        } else {
          renderCache.prefilledSceneKeyB = "";
        }
      } else {
        renderCache.prefilledSceneKeyB = "";
        renderCache.sceneKeyB = sKey;
      }
    }
    fctx.setTransform(1, 0, 0, 1, 0, 0);
    drawActiveOverlay(fctx, frameBuf, w, h, dpr, t, sOff, side);
  }
  drawCameraReticle(fctx, w, h, dpr, t, sOff, badgeInfo(t, sOff));
  if (isA) renderCache.frameKeyA = fKey;
  else renderCache.frameKeyB = fKey;
  return { frameBuf, changed: true };
}

function renderOnePane(canvas, side, t) {
  const { w, h, dpr } = syncCanvasSize(canvas);
  const { frameBuf, changed } = updateSideFrameBuffer(side, w, h, dpr, t);
  if (changed || canvas._lastBlitKey !== (side === 0 ? renderCache.frameKeyA : renderCache.frameKeyB)) {
    const ctx = getOpaqueCtx(canvas);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(frameBuf, 0, 0);
    canvas._lastBlitKey = side === 0 ? renderCache.frameKeyA : renderCache.frameKeyB;
  }
}

// Pure sub-pixel-continuous two-blit split-curtain composite (< 0.5 ms per pointermove,
// zero scene/blur redraw, zero getBoundingClientRect(), zero DOM layout reflow).
function compositeSplitCurtain(canvas) {
  const { w, h, dpr } = syncCanvasSize(canvas);
  if (
    frameBufA.width !== w ||
    frameBufA.height !== h ||
    frameBufB.width !== w ||
    frameBufB.height !== h
  ) {
    if (!state.wasm) return;
    const t = telemView();
    updateSideFrameBuffer(0, w, h, dpr, t);
    updateSideFrameBuffer(1, w, h, dpr, t);
  }

  const ctx = getOpaqueCtx(canvas);
  ctx.setTransform(1, 0, 0, 1, 0, 0);

  const ratio = clamp(state.splitRatio, 0.1, 0.9);
  const splitX = ratio * w;
  const ix = clamp(Math.floor(splitX), 0, w);
  const frac = splitX - ix;

  if (ix > 0) {
    ctx.drawImage(frameBufA, 0, 0, ix, h, 0, 0, ix, h);
  }
  if (ix < w) {
    ctx.drawImage(frameBufB, ix, 0, w - ix, h, ix, 0, w - ix, h);
  }
  if (frac > 1e-3 && ix >= 0 && ix < w) {
    ctx.globalAlpha = frac;
    ctx.drawImage(frameBufA, ix, 0, 1, h, ix, 0, 1, h);
    ctx.globalAlpha = 1;
  }

  // Crisp sub-pixel vertical curtain hairline + >= 48x48 CSS px tactile < > handle.
  const handleY = h * 0.54;
  const handleR = 24 * dpr;
  ctx.save();
  ctx.strokeStyle = "rgba(0, 0, 0, 0.5)";
  ctx.lineWidth = Math.max(3, 3 * dpr);
  ctx.beginPath();
  ctx.moveTo(splitX, 0);
  ctx.lineTo(splitX, h);
  ctx.stroke();

  ctx.strokeStyle = "rgba(255, 255, 255, 0.94)";
  ctx.lineWidth = Math.max(1.5, 1.6 * dpr);
  ctx.beginPath();
  ctx.moveTo(splitX, 0);
  ctx.lineTo(splitX, h);
  ctx.stroke();

  ctx.fillStyle = state.splitDragging ? "rgba(18, 17, 15, 0.96)" : "rgba(22, 21, 19, 0.9)";
  ctx.beginPath();
  ctx.arc(splitX, handleY, handleR, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = Math.max(1.8, (state.splitDragging ? 2.2 : 1.8) * dpr);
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
  canvas._lastBlitKey = `split|${renderCache.frameKeyA}|${renderCache.frameKeyB}|${splitX.toFixed(3)}`;
}

function updateSplitRatio(canvas, nextRatio) {
  const clamped = clamp(nextRatio, 0.1, 0.9);
  state.splitRatio = clamped;
  const ariaVal = Math.round(clamped * 100);
  if (ariaVal !== renderCache.lastSplitAria) {
    renderCache.lastSplitAria = ariaVal;
    canvas.setAttribute("aria-valuenow", String(ariaVal));
  }
  compositeSplitCurtain(canvas);
}

function renderSplitCanvas(canvas, t) {
  const { w, h, dpr } = syncCanvasSize(canvas);
  if (state.viewMode === "single") {
    const side = state.singleSide === "a" ? 0 : 1;
    const { frameBuf, changed } = updateSideFrameBuffer(side, w, h, dpr, t);
    const fKey = `single|${side}|${side === 0 ? renderCache.frameKeyA : renderCache.frameKeyB}`;
    if (changed || canvas._lastBlitKey !== fKey) {
      const ctx = getOpaqueCtx(canvas);
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.drawImage(frameBuf, 0, 0);
      canvas._lastBlitKey = fKey;
    }
    return;
  }

  const resA = updateSideFrameBuffer(0, w, h, dpr, t);
  const resB = updateSideFrameBuffer(1, w, h, dpr, t);
  const splitX = clamp(state.splitRatio, 0.1, 0.9) * w;
  const splitKey = `split|${renderCache.frameKeyA}|${renderCache.frameKeyB}|${splitX.toFixed(3)}`;
  if (resA.changed || resB.changed || canvas._lastBlitKey !== splitKey) {
    compositeSplitCurtain(canvas);
  }
}

function renderViewfinders() {
  if (!state.wasm) return;
  const t = telemView();
  if (state.viewMode === "dual") {
    renderOnePane(dom.vfA, 0, t);
    renderOnePane(dom.vfB, 1, t);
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
  const narrowPhone = window.innerWidth <= 430;
  const showAuto = tapActive || afLocked;

  setText(dom.lblCamera, shortCameraTitle(cam, phone, narrowPhone));
  setText(dom.lblScene, shortSceneTitle(state.sceneIdx, narrowPhone));

  const modeWord = MODE_NAMES[state.modeIdx];
  setText(
    dom.lblExposure,
    phone
      ? showAuto || (narrowPhone && state.modeIdx === 1)
        ? fmtF(ap)
        : `${fmtF(ap)} · ${modeWord}`
      : `${fmtF(ap)} · ${lightWord(ev)} · ${modeWord}`
  );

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
  setText(
    dom.lblOverlay,
    phone
      ? narrowPhone
        ? ovCompact
        : state.overlay === "off"
          ? "Overlay"
          : ovShort
      : `Overlay: ${ovShort}`
  );

  if (dom.lblTracking) {
    setText(dom.lblTracking, "Tracking");
  }
  setAttr(dom.btnTracking, "aria-pressed", String(state.modeIdx === 3));
  setHidden(dom.btnAuto, !showAuto);
  const grainTier = ev >= 5.5 ? "off" : ev >= 2.2 ? "low" : ev >= -1.0 ? "mid" : "high";
  if (dom.shell.dataset.grain !== grainTier) dom.shell.dataset.grain = grainTier;
  syncViewfinderHuds(t);

  if (OVERLAY_META[state.overlay].legend) {
    setText(dom.legend, OVERLAY_META[state.overlay].legend);
    setHidden(dom.legend, false);
  } else {
    setHidden(dom.legend, true);
  }

  const bOff = TELEM_GLOBAL + TELEM_SYS;
  const editOff = state.editSide === 0 ? TELEM_GLOBAL : bOff;
  const prov = Math.round(t[editOff + 27]);
  setText(dom.lblShiftProv, SHIFT_PROV_NAMES[prov] || "Off");
  syncAlgorithmAndOpticsUi(t);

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

function syncAlgorithmAndOpticsUi(t = null) {
  const caps = effectiveHardwareCaps(t);
  for (const sel of [dom.selPresetA, dom.selPresetB]) {
    if (!sel) continue;
    for (const opt of sel.options) {
      const want = presetMenuLabel(Number(opt.value), caps);
      if (opt.textContent !== want) opt.textContent = want;
    }
  }
  const optText = formatFocalFov(caps.focalMm, caps.equiv35Mm, caps.hfovDeg);
  if (dom.camFovBar) {
    const fmt =
      state.hwSensorW !== null
        ? `${caps.sensorW.toFixed(1)} × ${caps.sensorH.toFixed(1)} mm`
        : `${displaySensorFormat(caps.cam.sensorFormat)} (${caps.sensorW.toFixed(1)} × ${caps.sensorH.toFixed(1)} mm)`;
    setText(dom.camFovBar, `${optText} · ${fmt}`);
  }
  if (dom.valHwFocal) {
    setText(dom.valHwFocal, optText);
  }
  if (dom.valHwSensorW) {
    setText(
      dom.valHwSensorW,
      state.hwSensorW !== null
        ? `${caps.sensorW.toFixed(1)} mm (custom)`
        : `${caps.sensorW.toFixed(1)} mm (default)`
    );
  }
  if (dom.algoHw) {
    setText(
      dom.algoHw,
      `${optText} · ${caps.phaseLabel} · ${caps.hasShift ? "±160 µm shift" : "fixed sensor"}`
    );
  }
  const sa = caps.cam?.stockAf || null;
  const usesStock = state.presetA === 0 || state.presetB === 0;
  const showFuji = Boolean(sa?.isFuji && usesStock);
  const fuji = showFuji ? activeFujiSet() : null;
  if (dom.fujiSetField) setHidden(dom.fujiSetField, !showFuji);
  if (showFuji && dom.selFujiSet && dom.selFujiSet.value !== String(state.fujiAfcSet)) {
    dom.selFujiSet.value = String(state.fujiAfcSet);
  }
  if (showFuji && fuji && dom.fujiSetHint) {
    setText(
      dom.fujiSetHint,
      `Tracking sensitivity ${fuji.trackingSensitivity}/4 · Speed ${fuji.speedTrackingSensitivity}/2 · ${fuji.zoneSwitch} zone · ${Math.round(fuji.holdMs)} ms hold`
    );
  }
  if (dom.algoProvBadge) {
    if (usesStock && sa) {
      if (dom.algoProvBadge.dataset.prov !== sa.provenance) {
        dom.algoProvBadge.dataset.prov = sa.provenance;
      }
      setText(dom.algoProvBadge, sa.provenanceLabel);
      const sideWord =
        state.presetA === 0 && state.presetB === 0
          ? "A & B"
          : state.presetA === 0
            ? "System A"
            : "System B";
      const setSuffix = fuji ? ` · Set ${fuji.set}` : "";
      if (dom.algoProvTitle) setText(dom.algoProvTitle, `${sideWord}: ${sa.pillLabel}${setSuffix}`);
      if (dom.algoProvNote) setText(dom.algoProvNote, sa.provenanceNote || "");
      if (dom.algoSummary) setText(dom.algoSummary, plainEnglishStockText(sa.mechanismSummary, fuji));
    } else {
      if (dom.algoProvBadge.dataset.prov !== "open_custom") {
        dom.algoProvBadge.dataset.prov = "open_custom";
      }
      setText(dom.algoProvBadge, "Open algorithms");
      if (dom.algoProvTitle) {
        setText(dom.algoProvTitle, `Verified ${displayCameraName(caps.cam.name)} hardware`);
      }
      if (dom.algoProvNote) {
        setText(
          dom.algoProvNote,
          sa
            ? `Manual preset override active; choose ${sa.pillLabel} (${sa.provenanceLabel}) to compare against this camera's stock model.`
            : "Manual preset override active on both sides."
        );
      }
      if (dom.algoSummary) {
        setText(
          dom.algoSummary,
          "Both sides are running open baseline or custom focus presets on the same verified camera plant."
        );
      }
    }
  }
  const stA = describeFourStages(state.presetA, 0, caps);
  const stB = describeFourStages(state.presetB, 1, caps);
  for (let i = 0; i < 4; i++) {
    if (dom.algoAS[i]) setText(dom.algoAS[i], stA[i]);
    if (dom.algoBS[i]) setText(dom.algoBS[i], stB[i]);
  }
  const colA = `A · ${presetPillLabel(state.presetA, caps)}`;
  const colB = `B · ${presetPillLabel(state.presetB, caps)}`;
  const provA = presetProvenanceLabel(state.presetA, caps, true);
  const provB = presetProvenanceLabel(state.presetB, caps, true);
  if (dom.whyTagA) setText(dom.whyTagA, `${colA} · ${provA}`);
  if (dom.whyTagB) setText(dom.whyTagB, `${colB} · ${provB}`);
  if (dom.inspectThA) setText(dom.inspectThA, colA);
  if (dom.inspectThB) setText(dom.inspectThB, colB);
  if (dom.batchThA && !state.batchResultsLocked) setText(dom.batchThA, colA);
  if (dom.batchThB && !state.batchResultsLocked) setText(dom.batchThB, colB);
}
function formatFocusSource(rawSrc, targetCode, hasMask) {
  if (targetCode === 0) return rawSrc.replace(/^(?:subject-)?masked /, "unmasked zone ");
  if (!hasMask) return rawSrc.replace(/^(?:subject-)?masked /, "unmasked box ");
  return rawSrc;
}

function describeWhy(t, sOff) {
  const binfo = badgeInfo(t, sOff);
  const focus = fmtDist(t[sOff]);
  const targetM = fmtDist(t[45]);
  const targetLayer = LAYER_NAMES[Math.round(t[46])] || "target";
  const rawSrc = SOURCE_NAMES[Math.round(t[sOff + 69])] || "optical focus";
  const targetCode = Math.round(t[sOff + 50]);
  const hasMask = Math.round(t[sOff + 60]) > 0;
  const src = formatFocusSource(rawSrc, targetCode, hasMask);
  const tkind = TARGET_NAMES[targetCode] || "focus area";
  const ign = Math.round(clamp(t[sOff + 59], 0, 1) * 100);
  const idMs = t[sOff + 106];
  const settleMs = t[sOff + 107];
  const code = Math.round(t[sOff + 18]);
  const trackState = Math.round(t[sOff + 49]);

  const frameState = Math.round(t[sOff + 121] || 0);
  const isCont = state.modeIdx === 3 || state.modeIdx === 1;
  const sidePreset = sOff === TELEM_GLOBAL ? state.presetA : state.presetB;
  const stockId = currentCam()?.stockAf?.profileId || "";
  const isRicohStock = sidePreset === 0 && stockId.startsWith("ricoh_gr");
  const isFaceOrEye = targetCode === 1 || targetCode === 2 || targetCode === 3;
  if (isRicohStock && isCont) {
    const hasTap = t[42] > 0.5;
    const inPhase = (t[sOff + 83] || 0) > 5;
    const sweepHz = Math.round(currentCam()?.maxContrastHz || 200);
    if (trackState === TRACK_STATE_COASTING) {
      return `Holding last ${tkind.toLowerCase()} box at ${focus} for up to 15 missed frames (no speed prediction; target at ${targetM}).`;
    }
    if (targetCode === 0 && hasTap) {
      return `Target box dropped (frozen 8×8 brightness patch drops on the 6th miss; face box drops after 15 missed frames). Holding search area at ${focus} while ${targetLayer} sits at ${targetM}.`;
    }
    if (targetCode === 6 && (code === 1 || code === 2)) {
      const lagNote =
        frameState === 4
          ? ` — lagging behind the ${targetLayer} at ${targetM}`
          : ` (target at ${targetM})`;
      return code === 1
        ? `Following a tapped spot with a frozen 8×8 brightness patch (±4 cells/frame, no color or speed prediction) while running a reactive contrast sweep at ${focus}${lagNote}.`
        : `Locked at ${focus} via a frozen 8×8 brightness patch (±4 cells/frame, never updated; drops on the 6th miss) after a reactive contrast sweep${lagNote}.`;
    }
    if (code === 1 && isFaceOrEye) {
      const sweepDesc = inPhase
        ? `a reactive 24-step backoff and up to ${sweepHz} Hz contrast sweep`
        : `a pure contrast sweep (outside the phase zone, up to ${sweepHz} Hz)`;
      return `${tkind} box stays on the subject, while focus at ${focus} trails ${targetM} during ${sweepDesc} — Ricoh stock never locks on phase alone and adds no speed prediction.`;
    }
    if (code === 2 && isFaceOrEye) {
      const timeStr =
        idMs > 0 && settleMs > 0
          ? ` (ID ${fmtMs(idMs)}, settled in ${fmtMs(settleMs)})`
          : settleMs > 0
            ? ` (settled in ${fmtMs(settleMs)})`
            : "";
      return `Locked sharply on ${tkind.toLowerCase()} at ${focus}${timeStr} after a contrast sweep. Holds steady with no speed prediction until the box shifts or contrast drops.`;
    }
  }
  if (trackState === TRACK_STATE_COASTING && isCont) {
    if (frameState === 5) {
      return `Coasting at ${focus} after drifting onto a competing foreground subject (target at ${targetM}).`;
    }
    if (frameState === 4) {
      return `Coasting at ${focus}, lagging behind the ${targetLayer}'s true path (${targetM}); awaiting re-lock.`;
    }
    if (frameState === 1 || frameState === 2 || frameState === 3) {
      return `Holding tracked trajectory at ${focus} behind foreground cover (aligned with target, no swap).`;
    }
    return `Coasting focus at ${focus} while subject is temporarily obscured or outside frame.`;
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
  const grid = Math.round(t[bOff + 60]);
  const ign = Math.round(clamp(t[bOff + 59], 0, 1) * 100);
  dom.st2.textContent =
    tid > 0
      ? grid > 0
        ? `${tkind} #${tid} · ${grid}×${grid} mask${ign > 1 ? ` (${ign}% ignored)` : ""}`
        : `${tkind} #${tid} · unmasked box`
      : "Fixed center zone (unmasked)";

  const rawSrc = SOURCE_NAMES[Math.round(t[bOff + 69])] || "optical focus";
  const src = formatFocusSource(rawSrc, Math.round(t[bOff + 50]), grid > 0);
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
  const aDrops = Math.round(Math.max(0, t[aOff + 113] || 0));
  const bDrops = Math.round(Math.max(0, t[bOff + 113] || 0));
  const aSwaps = Math.round(Math.max(0, t[aOff + 114] || 0));
  const bSwaps = Math.round(Math.max(0, t[bOff + 114] || 0));
  const aScored = Math.round(Math.max(0, t[aOff + 117] || 0));
  const bScored = Math.round(Math.max(0, t[bOff + 117] || 0));
  const aHeld = t[aOff + 111];
  const bHeld = t[bOff + 111];
  const aInLoss = (t[aOff + 127] || 0) >= 0.5;
  const bInLoss = (t[bOff + 127] || 0) >= 0.5;
  const hasRecovery =
    aDrops > 0 ||
    bDrops > 0 ||
    (Number.isFinite(aReSettle) && aReSettle >= 0) ||
    (Number.isFinite(bReSettle) && bReSettle >= 0);

  const fmtRecoveryCell = (off, drops, swaps, scored, held, inLoss, rid, rst) => {
    if (drops === 0 && swaps === 0) {
      if (!(scored > 0)) return "—";
      if (!(Number.isFinite(held) && held > 0)) return "Not acquired";
      return held >= 99.5 ? "Held throughout (0 drops)" : "— (0 drops)";
    }
    if (inLoss) {
      const pendMs = t[off + 125];
      const pendId = t[off + 126];
      if (Number.isFinite(pendId) && pendId >= 0 && Number.isFinite(pendMs) && pendMs >= 0) {
        return `${fmtRelockMs(pendId)} / settling (${fmtRelockMs(pendMs)})`;
      }
      if (Number.isFinite(pendMs) && pendMs > 0) return `Lost (${fmtRelockMs(pendMs)})`;
      return "Lost (behind cover)";
    }
    if (!Number.isFinite(rid) && !Number.isFinite(rst)) return "—";
    return `${fmtRelockMs(rid)} / ${fmtRelockMs(rst)}`;
  };

  const fmtMeanRelockCell = (off, drops, swaps, scored, held, inLoss, meanMs) => {
    if (drops === 0 && swaps === 0) {
      if (!(scored > 0)) return "—";
      return Number.isFinite(held) && held > 0 ? "— (0 drops)" : "Not acquired";
    }
    const hasMean = Number.isFinite(meanMs) && meanMs >= 0;
    if (inLoss) {
      if (hasMean) return `${fmtRelockMs(meanMs)} (lost)`;
      const pendMs = t[off + 125];
      return Number.isFinite(pendMs) && pendMs > 0
        ? `Lost (${fmtRelockMs(pendMs)})`
        : "Lost (behind cover)";
    }
    return hasMean ? fmtRelockMs(meanMs) : "—";
  };

  const winLowerMs = (va, vb, tol) => {
    const ha = Number.isFinite(va) && va > 0;
    const hb = Number.isFinite(vb) && vb > 0;
    if (ha && hb) return vb + tol < va ? 1 : va + tol < vb ? -1 : 0;
    if (hb && !ha) return 1;
    if (ha && !hb) return -1;
    return 0;
  };

  const winRelock = (va, vb, tol, dropsA, dropsB, scoredA, scoredB, heldA, heldB, lossA, lossB) => {
    const acqA = scoredA > 0 && Number.isFinite(heldA) && heldA > 0;
    const acqB = scoredB > 0 && Number.isFinite(heldB) && heldB > 0;
    const cleanA = acqA && dropsA === 0;
    const cleanB = acqB && dropsB === 0;
    if (cleanB && !cleanA && (dropsA > 0 || (scoredA > 0 && !acqA))) return 1;
    if (cleanA && !cleanB && (dropsB > 0 || (scoredB > 0 && !acqB))) return -1;
    if (!acqA && !acqB) return 0;
    const ha = acqA && dropsA > 0 && !lossA && Number.isFinite(va) && va >= 0;
    const hb = acqB && dropsB > 0 && !lossB && Number.isFinite(vb) && vb >= 0;
    if (ha && hb) return vb + tol < va ? 1 : va + tol < vb ? -1 : 0;
    if (hb && !ha && (dropsA > 0 || (scoredA > 0 && !acqA))) return 1;
    if (ha && !hb && (dropsB > 0 || (scoredB > 0 && !acqB))) return -1;
    return 0;
  };

  const inspectCaps = effectiveHardwareCaps(t);
  const rows = [
    [
      "Model source",
      presetProvenanceLabel(state.presetA, inspectCaps, true),
      presetProvenanceLabel(state.presetB, inspectCaps, true),
      0,
    ],
    ["ID time", fmtMs(aId), fmtMs(bId), winLowerMs(aId, bId, 1)],
    ["Focus settle", fmtMs(aSettle), fmtMs(bSettle), winLowerMs(aSettle, bSettle, 2)],
    ["Optical & motor delta", fmtDeltaMs(aId, aSettle), fmtDeltaMs(bId, bSettle), 0],
  ];

  if (showTrack || hasRecovery) {
    rows.push([
      "Re-ID / Re-settle",
      fmtRecoveryCell(aOff, aDrops, aSwaps, aScored, aHeld, aInLoss, aReId, aReSettle),
      fmtRecoveryCell(bOff, bDrops, bSwaps, bScored, bHeld, bInLoss, bReId, bReSettle),
      winRelock(aReSettle, bReSettle, 5, aDrops, bDrops, aScored, bScored, aHeld, bHeld, aInLoss, bInLoss),
    ]);
  }

  if (showTrack) {
    const aVisHeld = t[aOff + 122];
    const bVisHeld = t[bOff + 122];
    const aOccHeld = t[aOff + 123];
    const bOccHeld = t[bOff + 123];
    const aOccN = Math.round(Math.max(0, t[aOff + 124] || 0));
    const bOccN = Math.round(Math.max(0, t[bOff + 124] || 0));
    const aSharpTrk = t[aOff + 112];
    const bSharpTrk = t[bOff + 112];
    const aMeanRelock = t[aOff + 110];
    const bMeanRelock = t[bOff + 110];
    const aErrLive = t[aOff + 115];
    const bErrLive = t[bOff + 115];
    const aErrAvg = t[aOff + 116];
    const bErrAvg = t[bOff + 116];
    const occWin =
      aOccN > 0 && bOccN > 0 && Number.isFinite(aOccHeld) && Number.isFinite(bOccHeld)
        ? bOccHeld > aOccHeld + 1
          ? 1
          : aOccHeld > bOccHeld + 1
            ? -1
            : 0
        : 0;
    rows.push(
      [
        "Target held (all frames)",
        fmtTrackPct(aHeld, aDrops, aSwaps),
        fmtTrackPct(bHeld, bDrops, bSwaps),
        bHeld > aHeld + 1 ? 1 : aHeld > bHeld + 1 ? -1 : 0,
      ],
      [
        "Visible / behind cover",
        `${aOccN > 0 ? fmtPct(aVisHeld) : fmtTrackPct(aVisHeld, aDrops, aSwaps)} / ${aOccN > 0 ? fmtPct(aOccHeld) : "—"}`,
        `${bOccN > 0 ? fmtPct(bVisHeld) : fmtTrackPct(bVisHeld, bDrops, bSwaps)} / ${bOccN > 0 ? fmtPct(bOccHeld) : "—"}`,
        occWin,
      ],
      [
        "Sharp while tracking",
        fmtTrackPct(aSharpTrk, aDrops, aSwaps),
        fmtTrackPct(bSharpTrk, bDrops, bSwaps),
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
        fmtMeanRelockCell(aOff, aDrops, aSwaps, aScored, aHeld, aInLoss, aMeanRelock),
        fmtMeanRelockCell(bOff, bDrops, bSwaps, bScored, bHeld, bInLoss, bMeanRelock),
        winRelock(aMeanRelock, bMeanRelock, 5, aDrops, bDrops, aScored, bScored, aHeld, bHeld, aInLoss, bInLoss),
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

  const totN = Math.round(Math.max(0, t[bOff + 117] || 0));
  const occN = Math.round(Math.max(0, t[bOff + 124] || 0));
  const bDrops = Math.round(Math.max(0, t[bOff + 113] || 0));
  const bSwaps = Math.round(Math.max(0, t[bOff + 114] || 0));
  const aSwaps = Math.round(Math.max(0, t[aOff + 114] || 0));
  const bInLoss = (t[bOff + 127] || 0) >= 0.5;
  const bPend = t[bOff + 125];
  const bDone = Number.isFinite(t[bOff + 109]) && t[bOff + 109] >= 0 ? t[bOff + 109] : t[bOff + 110];
  const bHeldSummary = t[bOff + 111];
  const bRelockNote =
    bDrops === 0 && bSwaps === 0
      ? !(totN > 0)
        ? "acquiring"
        : !(Number.isFinite(bHeldSummary) && bHeldSummary > 0)
          ? "not acquired"
          : bHeldSummary >= 99.5
            ? "held throughout"
            : "0 drops"
      : bInLoss
        ? Number.isFinite(bPend) && bPend > 0
          ? `recovering (${fmtRelockMs(bPend)})`
          : "lost behind cover"
        : `re-lock ${fmtRelockMs(bDone)}`;
  const frameNote = occN > 0 ? `${totN} frames, ${occN} behind cover` : `${totN} frames`;
  dom.trackHealthSummary.textContent =
    `Gray = A · Blue = B (${frameNote}, true 3D path & depth) · B: ${bDrops} drops, ${bSwaps} swaps, ${bRelockNote} (A: ${aSwaps} swaps; re-lock timed after loss/re-emergence)`;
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
      const hfov = Number.isFinite(cam.hfovDeg)
        ? cam.hfovDeg
        : computeHorizontalFovDeg(cam.sensorW, cam.focalMm);
      eq.textContent = `${formatFocalFov(cam.focalMm, cam.equiv35Mm, hfov)} · ${fmtF(cam.minF)}`;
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

// Mirrors `sim/wasm/src/plant.rs::resolve_camera_profile` + `LensSpec::at_focal_length_mm`:
// when a custom focal length lies inside a zoom lens's `[zoomFocalW, zoomFocalT]`, linearly
// interpolate its widest f-number between `zoomMinFW` and `zoomMinFT`.
function effectiveLensMinF(cam) {
  const baseMinF = Math.max(1.0, Number(cam.minF) || 2.8);
  const maxF = Math.max(baseMinF, Number(cam.maxF) || 16);
  if (
    state.hwFocalMm !== null &&
    Number.isFinite(cam.zoomFocalW) &&
    Number.isFinite(cam.zoomFocalT) &&
    Number.isFinite(cam.zoomMinFW) &&
    Number.isFinite(cam.zoomMinFT)
  ) {
    const f = clamp(Number(state.hwFocalMm), 10, 135);
    if (f >= cam.zoomFocalW && f <= cam.zoomFocalT) {
      const span = Math.max(1e-9, cam.zoomFocalT - cam.zoomFocalW);
      const frac = clamp((f - cam.zoomFocalW) / span, 0, 1);
      return Math.min(maxF, Math.max(1.0, cam.zoomMinFW + frac * (cam.zoomMinFT - cam.zoomMinFW)));
    }
  }
  return baseMinF;
}

function syncApertureDial() {
  const cam = currentCam();
  const minF = effectiveLensMinF(cam);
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
  dom.patternBlock.hidden = state.sceneIdx !== 7;
  for (const btn of dom.patternBlock.querySelectorAll("[data-pattern]")) {
    btn.setAttribute("aria-pressed", String(Number(btn.dataset.pattern) === state.patternIdx));
  }
  dom.chipObsPole.hidden = state.sceneIdx !== 4 && state.sceneIdx !== 8;
  dom.chipObsPole.textContent = state.sceneIdx === 8 ? "Stone Pillar" : "Passing Pole";
  for (const btn of dom.popScene.querySelectorAll("[data-obs]")) {
    const bit = Number(btn.dataset.obs);
    btn.setAttribute("aria-pressed", String((state.obstacleBits & bit) !== 0));
  }
}

function selectCamera(idx) {
  cancelBatchIfRunning();
  state.cameraIdx = clamp(idx, 0, Math.max(0, state.cameras.length - 1));
  state.apertureOverride = null;
  state.hwFocalMm = null;
  state.hwSensorW = null;
  state.hwPhasePct = null;
  state.hwMotorScale = 1.0;
  state.hwShiftCap = 0;
  state.wasm.lab_set_camera(state.cameraIdx);
  const cam = currentCam();
  if (dom.hwFocal) dom.hwFocal.value = String(clamp(Number(cam.focalMm) || 18.3, 10, 135));
  if (dom.hwSensorW) dom.hwSensorW.value = String(clamp(Number(cam.sensorW) || 23.3, 8, 44));
  dom.hwPhase.value = String(Math.round(cam.phaseAreaPct));
  dom.valHwPhase.textContent = `Camera default (${Math.round(cam.phaseAreaPct)}%)`;
  dom.hwMotor.value = "1";
  dom.valHwMotor.textContent = "1.00× default";
  dom.hwShiftCap.value = "0";
  for (const el of dom.camList.querySelectorAll("[data-cam-idx]")) {
    el.setAttribute("aria-selected", String(Number(el.dataset.camIdx) === state.cameraIdx));
  }
  syncApertureDial();
  syncAlgorithmAndOpticsUi();
  invalidateRenderCaches();
  state.timeline.length = 0;
  renderViewfinders();
}

function selectScene(idx, forcedMode = null) {
  cancelBatchIfRunning();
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
  invalidateRenderCaches();
  syncSceneControls();
  renderViewfinders();
}

function setApertureLive(f) {
  const cam = currentCam();
  const minF = effectiveLensMinF(cam);
  const clamped = clamp(f, minF, Math.max(minF, cam.maxF || 16));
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
    if (!SCENES[state.sceneIdx]?.dynamic) {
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

function applyOpticsOverrides() {
  if (typeof state.wasm.lab_set_optics === "function") {
    state.wasm.lab_set_optics(state.hwFocalMm ?? -1, state.hwSensorW ?? -1);
  }
  syncApertureDial();
  invalidateRenderCaches();
  state.timeline.length = 0;
  renderViewfinders();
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

function syncViewControls() {
  const mode = state.viewMode;
  const sideUpper = state.singleSide === "a" ? "A" : "B";
  const otherUpper = state.singleSide === "a" ? "B" : "A";
  for (const btn of dom.drawer.querySelectorAll("[data-view-mode]")) {
    setAttr(btn, "aria-pressed", String(btn.dataset.viewMode === mode));
  }
  for (const btn of dom.drawer.querySelectorAll("[data-single-side]")) {
    setAttr(btn, "aria-pressed", String(btn.dataset.singleSide === state.singleSide));
  }
  if (dom.topViewGroup) {
    for (const btn of dom.topViewGroup.querySelectorAll("[data-top-view]")) {
      setAttr(btn, "aria-pressed", String(btn.dataset.topView === mode));
    }
  }
  if (dom.btnTopSingle) {
    setText(dom.btnTopSingle, mode === "single" ? `Single ${sideUpper}` : "Single");
    setAttr(
      dom.btnTopSingle,
      "aria-label",
      mode === "single"
        ? `Single viewfinder: System ${sideUpper}. Click to switch to System ${otherUpper}`
        : `Single viewfinder: System ${sideUpper} (shortcut V)`
    );
  }
  if (dom.btnViewCycle && dom.lblViewCycle) {
    const cycleWord = mode === "dual" ? "A|B" : mode === "split" ? "Split" : "Single";
    const cycleDesc =
      mode === "dual"
        ? isStackedDualLayout()
          ? "A and B stacked"
          : "A and B side by side"
        : mode === "split"
          ? "Split curtain"
          : `Single System ${sideUpper}`;
    setText(dom.lblViewCycle, cycleWord);
    setAttr(
      dom.btnViewCycle,
      "aria-label",
      `Viewfinder layout: ${cycleDesc}. Tap to switch A|B, Split, or Single`
    );
  }
}

function setSingleSide(side) {
  if (side !== "a" && side !== "b") return;
  state.singleSide = side;
  syncViewControls();
  renderViewfinders();
}

function setViewMode(mode) {
  if (!["dual", "split", "single"].includes(mode)) return;
  const changed = state.viewMode !== mode;
  state.viewMode = mode;
  dom.shell.dataset.view = mode;
  dom.dualGrid.hidden = mode !== "dual";
  dom.singleWrap.hidden = mode === "dual";
  dom.singleSideRow.hidden = mode !== "single";
  if (dom.vfSplit) {
    setAttr(dom.vfSplit, "role", mode === "single" ? "img" : "slider");
  }
  if (changed) {
    invalidateCanvasGeom();
  }
  syncViewControls();
  renderViewfinders();
}

function cycleViewMode() {
  const order = ["dual", "split", "single"];
  const idx = order.indexOf(state.viewMode);
  setViewMode(order[(idx + 1) % order.length]);
}

function populateFujiSetOptions() {
  if (!dom.selFujiSet || !state.fujiAfcSets.length) return;
  dom.selFujiSet.replaceChildren(
    ...state.fujiAfcSets.map((fp) => {
      const opt = document.createElement("option");
      opt.value = String(fp.set);
      opt.textContent = fp.name;
      opt.selected = Number(fp.set) === state.fujiAfcSet;
      return opt;
    })
  );
}

function syncSideTogglesFromPreset(side, presetIdx) {
  const row = PRESET_TOGGLES[presetIdx];
  if (row) state.customToggles[side] = row.slice();
  if (state.editSide === side) renderEditSideToggles();
}

function renderEditSideToggles() {
  const row = state.customToggles[state.editSide] || PRESET_TOGGLES[6];
  const [tracking, maskGrid, phase, cross, dfd, dark, stripe, shift] = row;
  const map = { 0: tracking, 2: phase, 3: cross, 4: dfd, 5: dark, 6: stripe };
  for (const cb of dom.drawer.querySelectorAll("[data-btog]")) {
    cb.checked = Boolean(map[Number(cb.dataset.btog)]);
  }
  dom.selMaskGrid.value = String(maskGrid);
  dom.selShiftMode.value = String(shift);
  for (const btn of dom.drawer.querySelectorAll("[data-edit-side]")) {
    btn.setAttribute("aria-pressed", String(Number(btn.dataset.editSide) === state.editSide));
  }
}

function setEditSide(side) {
  state.editSide = side === 0 ? 0 : 1;
  renderEditSideToggles();
  if (state.wasm) renderViewfinders();
}

function applyManualToggle(toggleId, value) {
  const side = state.editSide;
  const row = state.customToggles[side];
  if (toggleId === 1 || toggleId === 7) {
    row[toggleId] = Number(value);
  } else {
    row[toggleId] = Boolean(value);
  }
  if (side === 0) {
    state.presetA = 8;
    dom.selPresetA.value = "8";
  } else {
    state.presetB = 8;
    dom.selPresetB.value = "8";
  }
  if (typeof state.wasm.lab_set_toggle === "function") {
    state.wasm.lab_set_toggle(side, toggleId, value);
  } else if (side === 1) {
    state.wasm.lab_set_b_toggle(toggleId, value);
  }
  renderViewfinders();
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
  invalidateRenderCaches();

  const xf = stageTransform(rw, rh, Math.round(t[40]));
  const tx = clamp(t[43], 0.04, 0.96);
  const ty = clamp(t[44], 0.04, 0.96);
  const targetPxX = clamp(xf.ox + tx * xf.sw, 0, rw);
  const targetPxY = clamp(xf.oy + ty * xf.sh, 0, rh);
  const cropW = Math.round(rw * 0.24);
  const cropH = Math.round(rh * 0.24);
  const sx = Math.round(clamp(targetPxX - cropW * 0.5, 0, rw - cropW));
  const sy = Math.round(clamp(targetPxY - cropH * 0.5, 0, rh - cropH));

  const drawCrop = (dst, src, sOff) => {
    const ctx = dst.getContext("2d");
    ctx.clearRect(0, 0, dst.width, dst.height);
    ctx.drawImage(src, sx, sy, cropW, cropH, 0, 0, dst.width, dst.height);
    const cx = clamp(((targetPxX - sx) / cropW) * dst.width, 16, dst.width - 16);
    const cy = clamp(((targetPxY - sy) / cropH) * dst.height, 16, dst.height - 16);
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
  const loupeCaps = effectiveHardwareCaps(t);
  const nameA = presetPillLabel(state.presetA, loupeCaps);
  const nameB = presetPillLabel(state.presetB, loupeCaps);
  const provA = presetProvenanceLabel(state.presetA, loupeCaps, true);
  const provB = presetProvenanceLabel(state.presetB, loupeCaps, true);
  const latA = `ID ${fmtMs(t[aOff + 106])} · Settle ${fmtMs(t[aOff + 107])}`;
  const latB = `ID ${fmtMs(t[bOff + 106])} · Settle ${fmtMs(t[bOff + 107])}`;
  dom.loupeCapA.textContent = `A · ${nameA} (${provA}): ${biA.word} · ${latA} · ${fmtDist(t[aOff])} (${fmtPct(t[aOff + 3])} sharp)`;
  dom.loupeCapB.textContent = `B · ${nameB} (${provB}): ${biB.word} · ${latB} · ${fmtDist(t[bOff])} (${fmtPct(t[bOff + 3])} sharp)`;

  const tapped = t[42] > 0.5;
  const layer = LAYER_NAMES[Math.round(t[46])] || "target";
  const camShort = displayCameraName(loupeCaps.cam.name);
  dom.loupeSub.textContent = tapped
    ? `Magnified 1:1 crop on ${camShort} at your tapped ${layer} (${fmtDist(t[45])}) at ${fmtF(t[1])}.`
    : `Magnified 1:1 crop on ${camShort} at the ${layer} (${fmtDist(t[45])}) at ${fmtF(t[1])}.`;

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

// ---- Viewfinder touch / mouse gesture controller (zero-reflow pointer-captured split scrub) ----
function attachViewfinderGestures(canvas, isSplitCanvas) {
  let g = null;
  let lastHover = false;

  const isNearSplitHandle = (geom, clientX, clientY) => {
    if (!isSplitCanvas || state.viewMode !== "split") return false;
    const x = clientX - geom.left;
    const y = clientY - geom.top;
    const sx = state.splitRatio * geom.cssW;
    const sy = geom.cssH * 0.54;
    // >= 56x56 px circular handle hit target + slim curtain line (away from top pills), keeping
    // tap-to-focus effortless anywhere else in the viewfinder.
    return Math.hypot(x - sx, y - sy) <= SPLIT_GRAB_PX || (Math.abs(x - sx) <= 12 && y > 44);
  };

  canvas.addEventListener("pointermove", (e) => {
    if (!g) {
      if (isSplitCanvas && state.viewMode === "split") {
        const geom = syncCanvasSize(canvas);
        const near = isNearSplitHandle(geom, e.clientX, e.clientY);
        if (near !== lastHover) {
          lastHover = near;
          canvas.classList.toggle("is-split-hover", near);
        }
      }
      return;
    }
    if (e.pointerId !== g.id) return;
    const geom = g.geom;

    if (g.mode === "split") {
      // Pure sub-pixel-continuous cached-buffer composite: 0 getBoundingClientRect(), 0 blur/scene redraw.
      const nextRatio = (e.clientX - geom.left - g.grabOffsetX) / Math.max(1, geom.cssW);
      updateSplitRatio(canvas, nextRatio);
      return;
    }

    const dx = e.clientX - g.startX;
    const dy = e.clientY - g.startY;
    if (g.mode === "pending" && Math.hypot(dx, dy) >= TAP_SLOP_PX) {
      clearTimeout(g.holdTimer);
      g.mode = "pan";
      state.panning = true;
      canvas.classList.add("is-panning");
    }
    if (g.mode === "pan") {
      const xf = stageTransform(geom.cssW, geom.cssH, state.sceneIdx);
      state.panX = clamp(g.basePanX + dx / Math.max(120, xf.sw), -0.35, 0.35);
      state.panY = clamp(g.basePanY + dy / Math.max(120, xf.sh), -0.3, 0.3);
      state.wasm.lab_set_pan(state.panX, state.panY);
      renderViewfinders();
    }
  });

  canvas.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    if (state.openPopover) closePopovers();
    // Refresh & cache exact canvas geometry once on pointerdown (zero layout queries during drag).
    const geom = measureCanvasGeom(canvas);
    const mode = isNearSplitHandle(geom, e.clientX, e.clientY) ? "split" : "pending";
    try {
      canvas.setPointerCapture(e.pointerId);
    } catch {
      // Synthetic pointer events may omit active pointer capture.
    }
    const handleClientX = geom.left + state.splitRatio * geom.cssW;
    const grabOffsetX =
      mode === "split" && Math.abs(e.clientX - handleClientX) <= SPLIT_GRAB_PX
        ? (e.clientX - handleClientX) * 0.15
        : 0;
    const gesture = {
      id: e.pointerId,
      mode,
      geom,
      grabOffsetX,
      startX: e.clientX,
      startY: e.clientY,
      basePanX: state.panX,
      basePanY: state.panY,
      holdTimer: 0,
    };
    if (mode === "split") {
      e.preventDefault();
      state.splitDragging = true;
      canvas.classList.add("is-split-dragging");
      compositeSplitCurtain(canvas);
    } else {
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
    try {
      if (canvas.hasPointerCapture?.(e.pointerId)) {
        canvas.releasePointerCapture(e.pointerId);
      }
    } catch {
      // Ignore synthetic pointer release.
    }
    if (done.mode === "pan") {
      state.panning = false;
      canvas.classList.remove("is-panning");
      return;
    }
    canvas.classList.remove("is-panning");
    if (done.mode === "split") {
      state.splitDragging = false;
      canvas.classList.remove("is-split-dragging");
      const near = !cancelled && isNearSplitHandle(done.geom, e.clientX, e.clientY);
      lastHover = near;
      canvas.classList.toggle("is-split-hover", near);
      compositeSplitCurtain(canvas);
      return;
    }
    if (cancelled || done.mode !== "pending") return;

    const now = performance.now();
    const geom = done.geom;
    if (geom.cssW < 10 || geom.cssH < 10) return;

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
    // Exact analytical inverse of isotropic `stageTransform()` so touch maps 1:1 to scene space.
    const xf = stageTransform(geom.cssW, geom.cssH, state.sceneIdx);
    const nx = clamp((e.clientX - geom.left - xf.ox) / xf.sw, 0.02, 0.98);
    const ny = clamp((e.clientY - geom.top - xf.oy) / xf.sh, 0.02, 0.98);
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
    canvas.addEventListener("pointerleave", () => {
      if (!g && lastHover) {
        lastHover = false;
        canvas.classList.remove("is-split-hover");
      }
    });
    canvas.addEventListener("keydown", (e) => {
      if (state.viewMode !== "split") return;
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault();
        const step = e.shiftKey ? 0.1 : 0.02;
        updateSplitRatio(canvas, state.splitRatio + (e.key === "ArrowRight" ? step : -step));
      } else if (e.key === "Home") {
        e.preventDefault();
        updateSplitRatio(canvas, 0.1);
      } else if (e.key === "End") {
        e.preventDefault();
        updateSplitRatio(canvas, 0.9);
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
  const caps = effectiveHardwareCaps();
  state.batchRunLabels = {
    labelA: `A · ${presetPillLabel(state.presetA, caps)}`,
    labelB: `B · ${presetPillLabel(state.presetB, caps)}`,
    provA: presetProvenanceLabel(state.presetA, caps, true),
    provB: presetProvenanceLabel(state.presetB, caps, true),
    camShort: displayCameraName(caps.cam.name),
  };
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

  const caps = effectiveHardwareCaps();
  const snap = state.batchRunLabels || {
    labelA: `A · ${presetPillLabel(state.presetA, caps)}`,
    labelB: `B · ${presetPillLabel(state.presetB, caps)}`,
    provA: presetProvenanceLabel(state.presetA, caps, true),
    provB: presetProvenanceLabel(state.presetB, caps, true),
    camShort: displayCameraName(caps.cam.name),
  };
  const { labelA, labelB, provA, provB, camShort } = snap;
  const labelAWithProv = provA ? `${labelA} (${provA})` : labelA;
  const labelBWithProv = provB ? `${labelB} (${provB})` : labelB;
  state.batchResultsLocked = true;
  if (dom.batchThA) setText(dom.batchThA, labelA);
  if (dom.batchThB) setText(dom.batchThB, labelB);

  if (rep.trackingStress && b.heldPct !== null && a.heldPct !== null) {
    dom.batchSummary.textContent =
      `Across ${rep.trials} paired tracking runs on ${scopeWord} (${camShort}), ${labelBWithProv} held the target ` +
      `${Math.round(b.heldPct)}% of frames (${Math.round(b.trackingSharpPct ?? 0)}% sharp, ` +
      `${Math.round(b.swapsPer100 ?? 0)} swaps/100; ${bIdText}${bSettleText}) vs ${labelAWithProv} at ` +
      `${Math.round(a.heldPct)}% held (${Math.round(a.trackingSharpPct ?? 0)}% sharp, ` +
      `${Math.round(a.swapsPer100 ?? 0)} swaps/100, settle ${aSettleText}; ${b.safetyViolations} safety issues).`;
  } else {
    const deltaSharp = b.sharpPer100 - a.sharpPer100;
    const sign = deltaSharp >= 0 ? "+" : "";
    const fgCount = Math.round(b.falseGreenPer100);
    const fgWord = fgCount === 1 ? "false green lock" : "false green locks";
    dom.batchSummary.textContent =
      `Across ${rep.trials} paired shots on ${scopeWord} (${camShort}), ${labelBWithProv} delivered ` +
      `${b.sharpPer100.toFixed(0)} sharp photos vs ${a.sharpPer100.toFixed(0)} for ${labelAWithProv} ` +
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

  const relockRow = (label, va, vb, dropsA, dropsB, heldA, heldB, tol = 4) => {
    const ha = va !== null && va !== undefined && Number.isFinite(va) && va >= 0;
    const hb = vb !== null && vb !== undefined && Number.isFinite(vb) && vb >= 0;
    const da = dropsA ?? 0;
    const db = dropsB ?? 0;
    const hasHeldA = heldA !== null && heldA !== undefined && Number.isFinite(heldA);
    const hasHeldB = heldB !== null && heldB !== undefined && Number.isFinite(heldB);
    const acqA = hasHeldA && heldA > 0;
    const acqB = hasHeldB && heldB > 0;
    const fmtZero = (hasH, acq) => (!hasH ? "—" : acq ? "— (0 drops)" : "Not acquired");
    const fa = da <= 0 && !ha ? fmtZero(hasHeldA, acqA) : ha ? fmtRelockMs(va) : "Lost";
    const fb = db <= 0 && !hb ? fmtZero(hasHeldB, acqB) : hb ? fmtRelockMs(vb) : "Lost";
    const cleanA = acqA && da <= 0 && !ha;
    const cleanB = acqB && db <= 0 && !hb;
    let win = 0;
    if (cleanB && !cleanA && (da > 0 || (hasHeldA && !acqA))) win = 1;
    else if (cleanA && !cleanB && (db > 0 || (hasHeldB && !acqB))) win = -1;
    else if (acqA && acqB && ha && hb && Math.abs(vb - va) > tol) win = vb < va ? 1 : -1;
    else if (acqB && hb && !ha && (da > 0 || (hasHeldA && !acqA))) win = 1;
    else if (acqA && ha && !hb && (db > 0 || (hasHeldB && !acqB))) win = -1;
    return [label, fa, fb, win];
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
          relockRow(
            "Re-lock after loss (median)",
            a.medianRelockMs,
            b.medianRelockMs,
            a.dropsPer100,
            b.dropsPer100,
            a.heldPct,
            b.heldPct,
            4
          ),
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
    ["Model source", provA || "—", provB || "—", 0],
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
  if (dom.topViewGroup) {
    for (const btn of dom.topViewGroup.querySelectorAll("[data-top-view]")) {
      btn.addEventListener("click", () => {
        const target = btn.dataset.topView;
        if (target === "single" && state.viewMode === "single") {
          setSingleSide(state.singleSide === "b" ? "a" : "b");
        } else {
          setViewMode(target);
        }
      });
    }
  }
  if (dom.btnViewCycle) {
    dom.btnViewCycle.addEventListener("click", () => {
      closePopovers();
      cycleViewMode();
    });
  }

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

  if (dom.hwFocal) {
    dom.hwFocal.addEventListener("input", () => {
      state.hwFocalMm = clamp(Number(dom.hwFocal.value), 10, 135);
      applyOpticsOverrides();
    });
  }
  if (dom.hwSensorW) {
    dom.hwSensorW.addEventListener("input", () => {
      state.hwSensorW = clamp(Number(dom.hwSensorW.value), 8, 44);
      applyOpticsOverrides();
    });
  }
  dom.hwPhase.addEventListener("input", () => {
    state.hwPhasePct = Number(dom.hwPhase.value);
    dom.valHwPhase.textContent = `${Math.round(state.hwPhasePct)}% of frame`;
    applyHardwareOverrides();
  });
  dom.hwMotor.addEventListener("input", () => {
    state.hwMotorScale = Number(dom.hwMotor.value);
    dom.valHwMotor.textContent = `${state.hwMotorScale.toFixed(2)}× default`;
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
    btn.addEventListener("click", () => setViewMode(btn.dataset.viewMode));
  }
  for (const btn of dom.drawer.querySelectorAll("[data-single-side]")) {
    btn.addEventListener("click", () => setSingleSide(btn.dataset.singleSide));
  }
  dom.selPresetA.addEventListener("change", () => {
    state.presetA = Number(dom.selPresetA.value);
    state.wasm.lab_set_preset(0, state.presetA);
    syncSideTogglesFromPreset(0, state.presetA);
    if (state.presetA === 8) setEditSide(0);
    else renderViewfinders();
  });
  dom.selPresetB.addEventListener("change", () => {
    state.presetB = Number(dom.selPresetB.value);
    state.wasm.lab_set_preset(1, state.presetB);
    syncSideTogglesFromPreset(1, state.presetB);
    if (state.presetB === 8) setEditSide(1);
    else renderViewfinders();
  });
  if (dom.selFujiSet) {
    dom.selFujiSet.addEventListener("change", () => {
      state.fujiAfcSet = clamp(Math.round(Number(dom.selFujiSet.value) || 1), 1, 5);
      if (typeof state.wasm.lab_set_fuji_afc_set === "function") {
        state.wasm.lab_set_fuji_afc_set(state.fujiAfcSet);
      }
      state.timeline.length = 0;
      renderViewfinders();
    });
  }
  for (const btn of dom.drawer.querySelectorAll("[data-edit-side]")) {
    btn.addEventListener("click", () => setEditSide(Number(btn.dataset.editSide)));
  }
  for (const cb of dom.drawer.querySelectorAll("[data-btog]")) {
    cb.addEventListener("change", () => {
      applyManualToggle(Number(cb.dataset.btog), cb.checked ? 1 : 0);
    });
  }
  dom.selMaskGrid.addEventListener("change", () => {
    applyManualToggle(1, Number(dom.selMaskGrid.value));
  });
  dom.selShiftMode.addEventListener("change", () => {
    applyManualToggle(7, Number(dom.selShiftMode.value));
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

  if (typeof ResizeObserver === "function") {
    const vfResizeObs = new ResizeObserver((entries) => {
      for (const entry of entries) {
        invalidateCanvasGeom(entry.target);
      }
    });
    vfResizeObs.observe(dom.vfA);
    vfResizeObs.observe(dom.vfB);
    vfResizeObs.observe(dom.vfSplit);
  }

  window.addEventListener("resize", () => {
    invalidateCanvasGeom();
    syncViewControls();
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
      cycleViewMode();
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
  invalidateRenderCaches();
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
  state.fujiAfcSets = cat.fujiAfcSets || [];
  state.personHeadLoaded = Boolean(cat.personHeadLoaded);
  state.maskHeadLoaded = Boolean(cat.maskHeadLoaded);
  populateFujiSetOptions();
  updateWeightsStatus();

  // Boot straight into Erratic Sprint & Stop in Tracking mode with A|B dual view across all screens.
  state.sceneIdx = FLAGSHIP_TRACKING_SCENE;
  state.presetA = 0;
  state.presetB = 6;
  state.fujiAfcSet = 1;
  state.wasm.lab_set_camera(0);
  state.wasm.lab_set_scene(FLAGSHIP_TRACKING_SCENE);
  state.wasm.lab_set_preset(0, 0);
  state.wasm.lab_set_preset(1, 6);
  applyFocusMode(3);
  syncSideTogglesFromPreset(0, 0);
  syncSideTogglesFromPreset(1, 6);

  initGrainOverlays();
  buildCameraList();
  buildSceneList();
  const bootCam = currentCam();
  if (dom.hwFocal) dom.hwFocal.value = String(clamp(Number(bootCam.focalMm) || 18.3, 10, 135));
  if (dom.hwSensorW) dom.hwSensorW.value = String(clamp(Number(bootCam.sensorW) || 23.3, 8, 44));
  dom.hwPhase.value = String(Math.round(bootCam.phaseAreaPct));
  dom.valHwPhase.textContent = `Camera default (${Math.round(bootCam.phaseAreaPct)}%)`;
  syncApertureDial();
  syncAlgorithmAndOpticsUi();
  syncSceneControls();
  bindControls();
  setTheme(initialTheme, false);
  setViewMode("dual");

  state.wasm.lab_step(PHYSICS_DT_MS);
  recordTimelineSample(telemView());
  renderViewfinders();
  window.requestAnimationFrame(onFrame);
}

boot().catch((err) => {
  dom.toast.textContent = `Could not start autofocus engine: ${err?.message || err}`;
  dom.toast.hidden = false;
});
