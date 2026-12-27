// GR Autofocus Lab — zero-dependency, strict-CSP ES module driving the real
// `gr-af-core` + `gr-af-vision` dual-instance WebAssembly engine (`gr_af_lab_wasm.wasm`).

const GLOBAL_LEN = 40;
const SYS_LEN = 104;
const LV_W = 128;
const LV_H = 96;
const LV_RGB_BYTES = LV_W * LV_H * 3;
const BASE_VF_W = 640;
const BASE_VF_H = 480;

const PRESET_NAMES = [
  "Stock Camera",
  "Contrast-Only",
  "Hybrid Phase",
  "Stock + Subject/Obstacle Mask",
  "Upgraded Focus Loop Only",
  "Full 4-Stage Whole-System",
  "Full 4-Stage + Sensor-Shift",
  "Perfect-Mask Ceiling",
];

// Preset toggle configurations kept in sync with `AfSystemConfig::for_preset` in `sim/wasm`.
const PRESET_TOGGLES = [
  { track: false, grid: 0, phase: true, cross: false, contrast: true, dark: false, stripe: false, shift: 0 },
  { track: false, grid: 0, phase: false, cross: false, contrast: true, dark: false, stripe: false, shift: 0 },
  { track: false, grid: 0, phase: true, cross: false, contrast: true, dark: false, stripe: false, shift: 0 },
  { track: true, grid: 0, phase: true, cross: false, contrast: true, dark: false, stripe: false, shift: 0 },
  { track: false, grid: 0, phase: true, cross: false, contrast: true, dark: true, stripe: true, shift: 0 },
  { track: true, grid: 0, phase: true, cross: true, contrast: true, dark: true, stripe: true, shift: 0 },
  { track: true, grid: 0, phase: true, cross: true, contrast: true, dark: true, stripe: true, shift: 3 },
  { track: true, grid: 0, phase: true, cross: true, contrast: true, dark: true, stripe: true, shift: 0 },
];

const SCENE_SHORT = [
  "Street portrait",
  "Macro to street",
  "Outer corner",
  "Foreground obstacles",
  "Walking + pole",
  "Reframe + whip-pan",
  "Dim bar & night",
  "Blinds / stripes / wall",
];

const BADGE_INFO = [
  { label: "Idle · 0 mW", state: "idle" },
  { label: "Focusing…", state: "focusing" },
  { label: "Sharp lock", state: "locked" },
  { label: "False green", state: "false" },
  { label: "No lock (honest)", state: "honest" },
  { label: "Snap distance", state: "snap" },
  { label: "Coasting", state: "snap" },
];

const WAKE_LABELS = [
  "Zero-idle (0 mW)",
  "Macro park wait",
  "Parked from macro",
  "Motion hold",
  "Active (S1)",
  "Raise watch",
  "Raise ready",
  "Raise pre-focused",
  "Continuous track",
];
const FUSION_LABELS = [
  "Masked phase",
  "Multi-peak check",
  "Borrowed phase",
  "Contrast peak",
  "2-frame blur",
  "Reframe memory",
  "Subject-size jump",
  "Low signal",
];
const AFC_LABELS = ["Single-shot", "Holding lock", "Following", "Coasting", "Re-acquiring"];
const TARGET_LABELS = ["Zone", "Left eye", "Right eye", "Face", "Head", "Person", "Tapped point"];
const TRACK_STATE_LABELS = ["Searching", "Tracking", "Coasting", "Reframed", "Lost"];
const SHIFT_SHORT = ["Off", "Lateral X/Y", "Micro-step ±20 µm", "Fine focus ±160 µm"];
const SHIFT_EXPLAIN = [
  "Moves only the lens focus group. Zero sensor-shift coil power.",
  "Uses X/Y voice-coil sensor shift to steady low-light frames and nudge half a pixel across horizontal-only blinds and stripe aliasing.",
  "Steps the sensor ±20 µm along the lens axis across two frames to read instant, backlash-free focus direction in phase-blind corners and 0%-phase cameras.",
  "Drives the sensor ±160 µm along the lens axis for fast fine focus and micro-tracking while handing large macro/street jumps to the main lens motor (honest coil mJ billed).",
];
const PHASE_KIND_LABEL = {
  contrast_only: "0% phase (contrast only)",
  masked_1d: "phase",
  dual_pixel: "dual-pixel phase",
  quad_pd: "quad-phase",
};
const SHOOT_SHORT = ["Single-shot", "Continuous", "Full-press snap"];
const BAT_SHORT = ["Zero-idle", "Raise-to-shoot", "Pre-track", "Always-on"];

const $ = (id) => document.getElementById(id);

const state = {
  wasm: null,
  mem: null,
  ready: false,
  cameras: [],
  cameraIdx: 0,
  sceneIdx: 0,
  patternIdx: 0,
  obstacleBits: 0,
  presetA: 0,
  presetB: 5,
  bCustom: false,
  shootingMode: 0,
  batteryMode: 0,
  apertureF: 2.8,
  apertureCustom: false,
  phaseAreaPct: 64,
  phaseCustom: false,
  motorScale: 1.0,
  shiftCap: 0,
  evOverride: null,
  slowMo: false,
  paused: false,
  tool: "tap",
  paneMode: "both",
  theme: "light",
  personHeadLoaded: false,
  maskHeadLoaded: false,
  overlays: {
    phase: true,
    mask: true,
    tracker: true,
    shift: true,
    peaking: false,
    curve: true,
  },
  // Custom local photo or live webcam source (never uploaded anywhere).
  customImage: null,
  webcamStream: null,
  webcamVideo: null,
  webcamFeedCanvas: null,
  webcamFeedCtx: null,
  lastWebcamUploadMs: 0,
  // Frame timing & timeline ring buffer.
  lastRafMs: 0,
  fpsEma: 60,
  frameCounter: 0,
  history: [],
  maxHistory: 240,
  curveA: [],
  curveB: [],
  lastData: null,
  // Offscreen compositing planes for continuous per-layer optical DoF blur.
  layerCanvas: null,
  layerCtx: null,
  grainCanvas: null,
  grainCtx: null,
  supportsFilterBlur: false,
  smallBlurCanvas: null,
  smallBlurCtx: null,
  // Active drag state.
  dragging: false,
  dragStart: null,
  panOrigin: [0, 0],
  tapMarker: null,
  lastBatchSeed: 20261227,
};

// =============================================================================
// Initialization & WASM bridge
// =============================================================================

function initOffscreenBuffers() {
  state.layerCanvas = document.createElement("canvas");
  state.layerCanvas.width = BASE_VF_W;
  state.layerCanvas.height = BASE_VF_H;
  state.layerCtx = state.layerCanvas.getContext("2d");

  state.smallBlurCanvas = document.createElement("canvas");
  state.smallBlurCanvas.width = 160;
  state.smallBlurCanvas.height = 120;
  state.smallBlurCtx = state.smallBlurCanvas.getContext("2d");

  state.grainCanvas = document.createElement("canvas");
  state.grainCanvas.width = 160;
  state.grainCanvas.height = 120;
  state.grainCtx = state.grainCanvas.getContext("2d");

  state.webcamFeedCanvas = document.createElement("canvas");
  state.webcamFeedCanvas.width = LV_W;
  state.webcamFeedCanvas.height = LV_H;
  state.webcamFeedCtx = state.webcamFeedCanvas.getContext("2d", { willReadFrequently: true });

  // Feature-detect Canvas 2D `filter` blur support.
  const probe = document.createElement("canvas").getContext("2d");
  if (probe && "filter" in probe) {
    probe.filter = "blur(2px)";
    state.supportsFilterBlur = probe.filter === "blur(2px)";
  }
}

async function instantiateLabWasm() {
  const url = new URL("./gr_af_lab_wasm.wasm", import.meta.url);
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Engine download failed (HTTP ${resp.status})`);
  }
  let instance;
  if (
    WebAssembly.instantiateStreaming &&
    (resp.headers.get("content-type") || "").includes("application/wasm")
  ) {
    ({ instance } = await WebAssembly.instantiateStreaming(resp, {}));
  } else {
    const buf = await resp.arrayBuffer();
    ({ instance } = await WebAssembly.instantiate(buf, {}));
  }
  state.wasm = instance.exports;
  state.mem = instance.exports.memory;
  state.wasm.lab_init(20261227, 7);
}

async function tryLoadNeuralWeights() {
  try {
    const resp = await fetch(new URL("./person_head_nano_v1.q7", import.meta.url));
    if (!resp.ok) return;
    const bytes = new Uint8Array(await resp.arrayBuffer());
    const cap = state.wasm.lab_upload_cap();
    if (bytes.byteLength === 0 || bytes.byteLength > cap) return;
    const ptr = state.wasm.lab_upload_ptr();
    new Uint8Array(state.mem.buffer, ptr, bytes.byteLength).set(bytes);
    state.personHeadLoaded = state.wasm.lab_load_person_head(bytes.byteLength) === 1;
  } catch {
    // Optional weight blob; classical tracker continues cleanly offline.
  }
}

function readJsonFromWasm(byteLen) {
  const ptr = state.wasm.lab_json_ptr();
  const len = byteLen ?? state.wasm.lab_json_len();
  const slice = new Uint8Array(state.mem.buffer, ptr, len);
  return JSON.parse(new TextDecoder().decode(slice));
}

function loadCatalog() {
  const len = state.wasm.lab_build_catalog();
  const cat = readJsonFromWasm(len);
  state.cameras = cat.cameras || [];
  state.personHeadLoaded = Boolean(cat.personHeadLoaded);
  state.maskHeadLoaded = Boolean(cat.maskHeadLoaded);

  const sel = $("select-camera");
  sel.textContent = "";
  for (const cam of state.cameras) {
    const opt = document.createElement("option");
    opt.value = String(cam.index);
    opt.textContent = cam.name;
    sel.appendChild(opt);
  }
  sel.value = "0";
  syncCameraControlsFromProfile(0);
  updateModelStatusText();
}

function updateModelStatusText() {
  const el = $("model-status");
  const det = state.personHeadLoaded
    ? "PersonHead-Nano INT8 neural detector loaded (114 KB .q7)"
    : "Built-in skin/face/edge detector active";
  const gridText = ["16×16 (256-tile)", "8×8 (64-tile)", "4×4 (16-tile)"][
    Number($("select-mask-grid").value) || 0
  ];
  el.textContent = `${gridText} subject/obstacle mask tracker · ${det} · 4-stage optical + sensor-shift engine (100% local).`;
}

function syncCameraControlsFromProfile(idx) {
  const cam = state.cameras[idx];
  if (!cam) return;
  state.cameraIdx = idx;
  state.apertureF = cam.minF;
  state.apertureCustom = false;
  state.phaseAreaPct = Math.round(cam.phaseAreaPct);
  state.phaseCustom = false;
  state.motorScale = 1.0;
  state.shiftCap = 0;

  const apSlider = $("slider-aperture");
  apSlider.value = String(cam.minF.toFixed(1));
  $("out-aperture").textContent = `f/${cam.minF.toFixed(1)}`;

  $("slider-phase-area").value = String(state.phaseAreaPct);
  $("out-phase-area").textContent = `${state.phaseAreaPct}%`;
  $("slider-motor-speed").value = "1";
  $("out-motor-speed").textContent = "1.00×";
  $("select-shift-cap").value = "0";

  updateCameraSpecNote();
  updateHardwareBadge();
  updateShiftNotes();
}

function updateCameraSpecNote() {
  const cam = state.cameras[state.cameraIdx];
  if (!cam) return;
  const pdPct = state.phaseCustom ? state.phaseAreaPct : Math.round(cam.phaseAreaPct);
  const pdTxt =
    pdPct <= 0
      ? "0% phase"
      : `${pdPct}% ${PHASE_KIND_LABEL[cam.phaseKind] || "phase"}`;
  const ibisTxt = cam.hasIbis ? "IBIS" : "no IBIS";
  $("camera-spec-note").textContent = `${fmtFocal(cam.focalMm)} · f/${state.apertureF.toFixed(1)} · ${pdTxt} · ${ibisTxt}`;
  $("battery-pack-note").textContent = `${cam.batteryName} · ${Math.round(cam.ratedShots)} rated`;
}

function updateHardwareBadge() {
  const cam = state.cameras[state.cameraIdx];
  const parts = [];
  if (cam && state.apertureCustom && Math.abs(state.apertureF - cam.minF) > 0.05) {
    parts.push(`f/${state.apertureF.toFixed(1)}`);
  }
  if (state.phaseCustom) parts.push(`${state.phaseAreaPct}% phase`);
  if (Math.abs(state.motorScale - 1.0) > 0.02) parts.push(`${state.motorScale.toFixed(2)}× motor`);
  if (state.shiftCap !== 0) {
    parts.push(["auto", "X/Y IBIS", "what-if X/Y/Z", "shift off"][state.shiftCap]);
  }
  $("hw-override-badge").textContent = parts.length ? parts.join(" · ") : "Camera defaults";
}

function pushHardwareToWasm() {
  if (!state.wasm) return;
  state.wasm.lab_set_hardware(
    state.apertureCustom ? state.apertureF : -1,
    state.phaseCustom ? state.phaseAreaPct : -1,
    state.motorScale,
    state.shiftCap,
  );
  updateCameraSpecNote();
  updateHardwareBadge();
  updateShiftNotes();
  sampleAndRender(true);
}

function updateShiftNotes() {
  const mode = Number($("select-sensor-shift").value) || 0;
  const cam = state.cameras[state.cameraIdx];
  const hasIbis = cam ? cam.hasIbis : true;
  $("shift-explain").textContent = SHIFT_EXPLAIN[mode] || SHIFT_EXPLAIN[0];
  let note = "Lens only · 0 mJ coil";
  if (state.shiftCap === 3 && mode > 0) {
    note = "Locked off by hardware setting";
  } else if (mode === 1) {
    note = hasIbis || state.shiftCap === 1 ? "Built-in X/Y stabilizer" : "What-if hardware (no IBIS on body)";
  } else if (mode === 2) {
    note = hasIbis ? "±20 µm Z-step · experimental" : "±20 µm Z-step · what-if hardware";
  } else if (mode === 3) {
    note = hasIbis ? "±160 µm Z-trim · experimental" : "±160 µm Z-trim · what-if hardware";
  }
  $("shift-spec-note").textContent = note;
}

// =============================================================================
// Telemetry decoding
// =============================================================================

function readTelemetry() {
  const tPtr = state.wasm.lab_telem_ptr();
  const tLen = state.wasm.lab_telem_len();
  const f = new Float32Array(state.mem.buffer, tPtr, tLen);
  const mPtr = state.wasm.lab_mask_ptr();
  const m = new Uint8Array(state.mem.buffer, mPtr, 1024);

  const flags = Math.round(f[39]);
  const global = {
    timeMs: f[0],
    apertureF: f[1],
    ev: f[2],
    phaseAreaPct: f[3],
    pdafRect: [f[4], f[5], f[6], f[7]],
    subjectM: f[8],
    subjectZUm: f[9],
    shoulderM: f[10],
    midM: f[11],
    bgM: f[12],
    fenceM: f[13],
    branchM: f[14],
    glassesM: f[15],
    glareM: f[16],
    poleM: f[17],
    subjectXy: [f[18], f[19]],
    faceBox: [f[20], f[21], f[22], f[23]],
    torsoBox: [f[24], f[25], f[26], f[27]],
    poleX: f[28],
    poleHalfW: f[29],
    obstacleBits: Math.round(f[30]),
    gyro: [f[31], f[32]],
    panXy: [f[33], f[34]],
    critHalfUm: f[35],
    stdHalfUm: f[36],
    ratedShots: f[37],
    maxStrokeUm: Math.max(200, f[38]),
    hasIbis: (flags & 1) !== 0,
    hasPersonHead: (flags & 2) !== 0,
    hasMaskHead: (flags & 4) !== 0,
    whipPan: (flags & 8) !== 0,
    unfocusable: (flags & 16) !== 0,
  };

  const a = decodeSys(f, GLOBAL_LEN, m.subarray(0, 256), m.subarray(256, 512));
  const b = decodeSys(f, GLOBAL_LEN + SYS_LEN, m.subarray(512, 768), m.subarray(768, 1024));
  return { g: global, a, b };
}

function decodeSys(f, o, subjMask, obsMask) {
  const sflags = Math.round(f[o + 84]);
  const anchors = [];
  const ac = Math.min(2, Math.max(0, Math.round(f[o + 61])));
  for (let i = 0; i < ac; i++) {
    anchors.push({ x: f[o + 62 + i * 3], y: f[o + 63 + i * 3], conf: f[o + 64 + i * 3] });
  }
  const peaks = [];
  for (let i = 0; i < 3; i++) {
    const score = f[o + 87 + i * 3];
    const role = Math.round(f[o + 88 + i * 3]);
    if (role > 0 && score > 0.02) {
      peaks.push({ zUm: f[o + 86 + i * 3], score, role });
    }
  }
  const zonePhase = [];
  for (let i = 0; i < 9; i++) {
    zonePhase.push(f[o + 95 + i]);
  }
  return {
    focusM: f[o + 0],
    effZUm: f[o + 1],
    lensZUm: f[o + 2],
    sharpPct: f[o + 3],
    cocUm: f[o + 4],
    cocSensorPx: f[o + 5],
    blurEye: f[o + 6],
    blurShoulder: f[o + 7],
    blurMid: f[o + 8],
    blurBg: f[o + 9],
    blurFence: f[o + 10],
    blurBranch: f[o + 11],
    blurGlasses: f[o + 12],
    blurGlare: f[o + 13],
    blurPole: f[o + 14],
    dofNearM: f[o + 15],
    dofFarM: f[o + 16],
    hyperfocalM: f[o + 17],
    badge: Math.round(f[o + 18]),
    lockMs: f[o + 19],
    shiftZUm: f[o + 20],
    shiftZLimUm: f[o + 21],
    shiftXUm: f[o + 22],
    shiftYUm: f[o + 23],
    shiftXyLimUm: f[o + 24],
    shiftPowerMw: f[o + 25],
    shiftMode: Math.round(f[o + 26]),
    shiftProv: Math.round(f[o + 27]),
    coarseHandoffs: Math.round(f[o + 28]),
    lensMj: f[o + 29],
    cpuMj: f[o + 30],
    coilMj: f[o + 31],
    idleMj: f[o + 32],
    totalMj: f[o + 33],
    estShots: f[o + 34],
    reversals: Math.round(f[o + 35]),
    roi: [f[o + 36], f[o + 37], f[o + 38], f[o + 39]],
    trackBox: [f[o + 40], f[o + 41], f[o + 42], f[o + 43]],
    personBox: [f[o + 44], f[o + 45], f[o + 46], f[o + 47]],
    trackId: Math.round(f[o + 48]),
    trackState: Math.round(f[o + 49]),
    targetKind: Math.round(f[o + 50]),
    detConf: f[o + 51],
    appSim: f[o + 52],
    velXy: [f[o + 53], f[o + 54]],
    occludedMs: f[o + 55],
    sizeEstM: f[o + 56],
    sizeSigmaM: f[o + 57],
    maskSubjFrac: f[o + 58],
    maskObsFrac: f[o + 59],
    maskSide: Math.max(4, Math.round(f[o + 60])),
    anchors,
    wakeCode: Math.round(f[o + 68]),
    fusionCode: Math.round(f[o + 69]),
    afcCode: Math.round(f[o + 70]),
    reasonCode: Math.round(f[o + 71]),
    lockConfPct: f[o + 72],
    cpuMs: f[o + 73],
    stackK: Math.round(f[o + 74]),
    stackN: Math.round(f[o + 75]),
    iso: Math.round(f[o + 76]),
    expMs: f[o + 77],
    fps: f[o + 78],
    snrDb: f[o + 79],
    beliefZUm: f[o + 80],
    beliefSigmaUm: f[o + 81],
    secondPeakMass: f[o + 82],
    roiPdafPct: f[o + 83],
    isCeiling: (sflags & 1) !== 0,
    hunted: (sflags & 2) !== 0,
    wrongFirst: (sflags & 4) !== 0,
    ibisActive: (sflags & 8) !== 0,
    safetyViol: Math.round(f[o + 85]),
    peaks,
    zonePhase,
    subjMask,
    obsMask,
  };
}

function refreshCurves() {
  if (!state.wasm || !state.overlays.curve) return;
  const la = state.wasm.lab_curve_copy(0);
  state.curveA = readJsonFromWasm(la);
  const lb = state.wasm.lab_curve_copy(1);
  state.curveB = readJsonFromWasm(lb);
}

// =============================================================================
// Responsive DPR canvas sizing (ResizeObserver)
// =============================================================================

const canvasSizes = new WeakMap();

function fitCanvas(canvas, minH = 40) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(80, Math.round(rect.width || canvas.width));
  const cssH = Math.max(minH, Math.round(rect.height || canvas.height));
  const pw = Math.round(cssW * dpr);
  const ph = Math.round(cssH * dpr);
  if (canvas.width !== pw || canvas.height !== ph) {
    canvas.width = pw;
    canvas.height = ph;
  }
  canvasSizes.set(canvas, { w: cssW, h: cssH, dpr });
  return { w: cssW, h: cssH, dpr };
}

function setupResizeObserver() {
  if (typeof ResizeObserver === "undefined") return;
  const ro = new ResizeObserver(() => {
    if (state.lastData) renderAll(state.lastData);
  });
  for (const id of ["canvas-a", "canvas-b", "dof-a", "dof-b", "canvas-timeline", "canvas-energy"]) {
    const el = $(id);
    if (el) ro.observe(el);
  }
}

// =============================================================================
// Multi-plane Optical Depth-of-Field Viewfinder Renderer + Debug X-Ray Overlays
// =============================================================================

function drawBlurredPlane(dstCtx, w, h, blurPx, drawFn) {
  const r = Math.max(0, Math.min(22, blurPx));
  if (r < 0.35) {
    dstCtx.save();
    dstCtx.scale(w / BASE_VF_W, h / BASE_VF_H);
    drawFn(dstCtx);
    dstCtx.restore();
    return;
  }

  const lctx = state.layerCtx;
  lctx.setTransform(1, 0, 0, 1, 0, 0);
  lctx.clearRect(0, 0, BASE_VF_W, BASE_VF_H);
  drawFn(lctx);

  dstCtx.save();
  if (state.supportsFilterBlur) {
    const scaledR = (r * (w / BASE_VF_W)).toFixed(2);
    dstCtx.filter = `blur(${scaledR}px)`;
    dstCtx.drawImage(state.layerCanvas, 0, 0, w, h);
    dstCtx.filter = "none";
  } else {
    // Fallback multi-scale box-bilinear blur.
    const factor = Math.max(0.08, 1 / (1 + r * 0.45));
    const sw = Math.max(24, Math.round(160 * factor));
    const sh = Math.max(18, Math.round(120 * factor));
    state.smallBlurCtx.clearRect(0, 0, sw, sh);
    state.smallBlurCtx.drawImage(state.layerCanvas, 0, 0, sw, sh);
    dstCtx.imageSmoothingEnabled = true;
    dstCtx.drawImage(state.smallBlurCanvas, 0, 0, sw, sh, 0, 0, w, h);
  }
  dstCtx.restore();
}

function renderViewfinder(canvas, g, sys, curve, sideIdx, includeOverlays = true) {
  const { w, h, dpr } = fitCanvas(canvas, 120);
  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const isNight = g.ev < 2.2;
  const isPattern = state.sceneIdx === 7 && !getActiveCustomSource();
  const isMacro = state.sceneIdx === 1 && g.subjectM < 0.45 && !getActiveCustomSource();
  const customSrc = getActiveCustomSource();

  // Subtle hand-shake offset in dim light, visibly calmed when Lateral IBIS is active!
  const shakeGain = sys.ibisActive ? 0.16 : 1.0;
  const shakeScale = g.ev < 3 ? 4.5 : 1.4;
  const shakeX = clamp(g.gyro[0] * shakeScale * shakeGain, -10, 10);
  const shakeY = clamp(g.gyro[1] * shakeScale * shakeGain, -8, 8);
  const panShiftX = -g.panXy[0] * 180 + shakeX;
  const panShiftY = -g.panXy[1] * 120 + shakeY;

  // --- Plane 1: Far background (`bgM`, blurred by `sys.blurBg`) ---
  drawBlurredPlane(ctx, w, h, sys.blurBg, (c) => {
    if (customSrc) {
      drawCoverSource(c, customSrc, BASE_VF_W, BASE_VF_H, panShiftX * 0.25, panShiftY * 0.25);
    } else if (isNight) {
      drawNightBackground(c, panShiftX, panShiftY, sys.blurBg);
    } else if (isPattern) {
      drawPatternBackground(c);
    } else {
      drawDaylightStreetBackground(c, panShiftX, panShiftY, isMacro);
    }
  });

  // --- Plane 2: Midground architecture (`midM`, blurred by `sys.blurMid`) ---
  if (!customSrc && !isPattern) {
    drawBlurredPlane(ctx, w, h, sys.blurMid, (c) => {
      drawMidgroundStreet(c, panShiftX * 0.65, panShiftY * 0.65, isNight, isMacro);
    });
  }

  // --- Plane 3: Subject torso / shoulder (`shoulderM`, blurred by `sys.blurShoulder`) ---
  if (customSrc) {
    // Render mid-torso region of the user's photo/webcam at shoulder depth blur.
    drawBlurredPlane(ctx, w, h, sys.blurShoulder, (c) => {
      const tb = g.torsoBox;
      c.save();
      roundedRectPath(
        c,
        tb[0] * BASE_VF_W,
        tb[1] * BASE_VF_H,
        tb[2] * BASE_VF_W,
        tb[3] * BASE_VF_H,
        28,
      );
      c.clip();
      drawCoverSource(c, customSrc, BASE_VF_W, BASE_VF_H, shakeX * 0.3, shakeY * 0.3);
      c.restore();
    });
  } else if (!isPattern && !isMacro) {
    drawBlurredPlane(ctx, w, h, sys.blurShoulder, (c) => {
      drawSubjectTorso(c, g, isNight, shakeX, shakeY);
    });
  }

  // --- Plane 4: Primary subject plane — eye/face, macro object, pattern panel, or custom subject ---
  drawBlurredPlane(ctx, w, h, sys.blurEye, (c) => {
    if (customSrc) {
      const sx = g.subjectXy[0] * BASE_VF_W;
      const sy = g.subjectXy[1] * BASE_VF_H;
      c.save();
      c.beginPath();
      c.ellipse(sx, sy, BASE_VF_W * 0.21, BASE_VF_H * 0.24, 0, 0, Math.PI * 2);
      c.clip();
      drawCoverSource(c, customSrc, BASE_VF_W, BASE_VF_H, shakeX * 0.3, shakeY * 0.3);
      c.restore();
    } else if (isPattern) {
      drawPatternSubject(c, state.patternIdx, shakeX, shakeY);
    } else if (isMacro) {
      drawMacroSubject(c, g, shakeX, shakeY);
    } else {
      drawSubjectHeadAndEyes(c, g, isNight, shakeX, shakeY);
    }
  });

  // --- Plane 5: Foreground obstacles, each at its own exact optical CoC blur! ---
  const obs = g.obstacleBits;
  if ((obs & 4) !== 0 && !isPattern) {
    drawBlurredPlane(ctx, w, h, sys.blurGlasses, (c) => drawGlassesObstacle(c, g, shakeX, shakeY));
  }
  if ((obs & 2) !== 0) {
    drawBlurredPlane(ctx, w, h, sys.blurBranch, (c) => drawBranchesObstacle(c, panShiftX * 0.9));
  }
  if ((obs & 1) !== 0) {
    drawBlurredPlane(ctx, w, h, sys.blurFence, (c) => drawFenceObstacle(c, panShiftX * 0.85, isNight));
  }
  if ((obs & 8) !== 0) {
    drawBlurredPlane(ctx, w, h, sys.blurGlare, (c) => drawGlareObstacle(c, panShiftX * 0.5));
  }
  if ((obs & 16) !== 0 && g.poleX > -0.15 && g.poleX < 1.15) {
    drawBlurredPlane(ctx, w, h, sys.blurPole, (c) => drawPassingPole(c, g, isNight));
  }

  // --- EV exposure curve + deterministic identical-stimulus ISO photon/read grain ---
  drawEvExposureAndGrain(ctx, w, h, g, sys);

  // --- Optional Focus Peaking (highlights crisp edges inside the active DoF band) ---
  if (includeOverlays && state.overlays.peaking) {
    drawFocusPeaking(ctx, w, h, g, sys, isPattern, isMacro, Boolean(customSrc));
  }

  // --- Toggleable Model & AF X-Ray Debug Overlays ---
  if (includeOverlays) {
    if (state.overlays.phase) drawPhaseZoneOverlay(ctx, w, h, g, sys);
    if (state.overlays.mask) drawMaskHeatmapOverlay(ctx, w, h, sys);
    if (state.overlays.shift) drawBorrowAndShiftOverlay(ctx, w, h, g, sys);
    if (state.overlays.tracker) drawTrackerXrayOverlay(ctx, w, h, g, sys, sideIdx);
    if (state.overlays.curve) drawFocusCurveOverlay(ctx, w, h, g, sys, curve);
    drawEvCornerHud(ctx, w, h, g, sys);
  }

  ctx.restore();
}

function getActiveCustomSource() {
  if (state.webcamVideo && state.webcamVideo.readyState >= 2) return state.webcamVideo;
  if (state.customImage) return state.customImage;
  return null;
}

function drawCoverSource(c, src, dstW, dstH, ox, oy) {
  const sw = src.videoWidth || src.naturalWidth || src.width || dstW;
  const sh = src.videoHeight || src.naturalHeight || src.height || dstH;
  const scale = Math.max(dstW / sw, dstH / sh) * 1.04;
  const dw = sw * scale;
  const dh = sh * scale;
  const dx = (dstW - dw) * 0.5 + ox;
  const dy = (dstH - dh) * 0.5 + oy;
  c.drawImage(src, dx, dy, dw, dh);
}

function drawDaylightStreetBackground(c, ox, oy, isMacro) {
  // Warm editorial Tokyo morning sky + sunlit stone/brick facades + soft foliage bokeh.
  const sky = c.createLinearGradient(0, 0, 0, BASE_VF_H);
  sky.addColorStop(0, isMacro ? "#dfd6c7" : "#cfdbe4");
  sky.addColorStop(0.52, "#e5ddd0");
  sky.addColorStop(0.56, "#9c9488");
  sky.addColorStop(1, "#6f695f");
  c.fillStyle = sky;
  c.fillRect(0, 0, BASE_VF_W, BASE_VF_H);

  // Far facades with crisp window grids (gives an unmistakable visual DoF gauge!).
  const bx = ox * 0.35;
  const buildings = [
    { x: -30, y: 42, w: 175, h: 245, col: "#c9bfb0", win: "#6c7680" },
    { x: 155, y: 24, w: 165, h: 262, col: "#b8aea0", win: "#5b646d" },
    { x: 332, y: 58, w: 155, h: 228, col: "#cfc4b4", win: "#727b83" },
    { x: 496, y: 30, w: 185, h: 258, col: "#bcb1a1", win: "#5c646b" },
  ];
  for (const b of buildings) {
    c.fillStyle = b.col;
    c.fillRect(b.x + bx, b.y + oy * 0.2, b.w, b.h);
    c.fillStyle = b.win;
    for (let wy = b.y + 18; wy < b.y + b.h - 26; wy += 32) {
      for (let wx = b.x + 16; wx < b.x + b.w - 22; wx += 30) {
        c.fillRect(wx + bx, wy + oy * 0.2, 16, 20);
      }
    }
  }

  // Sunlit foliage & distant warm café glow circles (bloom into bokeh discs at wide aperture).
  const lights = [
    [118, 128, 22, "rgba(116, 146, 98, 0.72)"],
    [152, 114, 18, "rgba(148, 176, 118, 0.65)"],
    [470, 134, 26, "rgba(112, 142, 95, 0.72)"],
    [515, 118, 20, "rgba(235, 220, 180, 0.62)"],
    [262, 188, 12, "rgba(248, 214, 152, 0.78)"],
    [575, 198, 14, "rgba(248, 206, 138, 0.72)"],
  ];
  for (const [lx, ly, lr, col] of lights) {
    c.fillStyle = col;
    c.beginPath();
    c.arc(lx + bx, ly + oy * 0.2, lr, 0, Math.PI * 2);
    c.fill();
  }
}

function drawNightBackground(c, ox, oy, blurBg) {
  const g = c.createLinearGradient(0, 0, 0, BASE_VF_H);
  g.addColorStop(0, "#10131c");
  g.addColorStop(0.58, "#181922");
  g.addColorStop(1, "#1e1a18");
  c.fillStyle = g;
  c.fillRect(0, 0, BASE_VF_W, BASE_VF_H);

  // Dark street building silhouettes.
  const bx = ox * 0.35;
  c.fillStyle = "#14161f";
  c.fillRect(10 + bx, 40, 180, 250);
  c.fillRect(420 + bx, 25, 210, 265);

  // Warm bar lanterns & distant neon bokeh orbs whose physical disc grows with CoC.
  const rBoost = 1 + Math.min(1.1, blurBg * 0.06);
  const orbs = [
    [92, 132, 16, "rgba(252, 184, 88, 0.85)"],
    [138, 156, 12, "rgba(244, 112, 72, 0.78)"],
    [206, 118, 19, "rgba(255, 210, 128, 0.72)"],
    [452, 122, 18, "rgba(252, 174, 82, 0.85)"],
    [514, 152, 15, "rgba(116, 186, 232, 0.70)"],
    [568, 112, 20, "rgba(245, 118, 86, 0.78)"],
    [352, 168, 11, "rgba(255, 222, 152, 0.68)"],
    [68, 232, 10, "rgba(255, 198, 118, 0.65)"],
  ];
  for (const [lx, ly, lr, col] of orbs) {
    c.fillStyle = col;
    c.beginPath();
    c.arc(lx + bx, ly + oy * 0.2, lr * rBoost, 0, Math.PI * 2);
    c.fill();
  }
}

function drawPatternBackground(c) {
  c.fillStyle = "#cfc9be";
  c.fillRect(0, 0, BASE_VF_W, BASE_VF_H);
  c.fillStyle = "#bab3a6";
  c.fillRect(0, 350, BASE_VF_W, 130);
}

function drawMidgroundStreet(c, ox, oy, isNight, isMacro) {
  // Architectural café storefront pillar, warm sign band, and pavement perspective lines.
  c.fillStyle = isNight ? "#272320" : "#8b7d6b";
  c.fillRect(48 + ox, 168 + oy, 118, 148);
  c.fillStyle = isNight ? "#d9924c" : "#b85534";
  c.fillRect(44 + ox, 162 + oy, 126, 22);
  c.fillStyle = isNight ? "rgba(255, 214, 148, 0.55)" : "rgba(244, 236, 220, 0.82)";
  c.fillRect(62 + ox, 198 + oy, 88, 76);

  // Right-side crosswalk stripes & slim street bollard.
  c.fillStyle = isNight ? "rgba(210, 205, 196, 0.16)" : "rgba(244, 240, 232, 0.55)";
  for (let i = 0; i < 4; i++) {
    c.fillRect(420 + ox, 326 + i * 28 + oy, 168, 13);
  }
  if (isMacro) {
    // Café table edge under the close-up object.
    c.fillStyle = "#6c533d";
    c.fillRect(0, 356 + oy, BASE_VF_W, 124);
  }
}

function drawSubjectTorso(c, g, isNight, ox, oy) {
  const tb = g.torsoBox;
  const x = tb[0] * BASE_VF_W + ox;
  const y = tb[1] * BASE_VF_H + oy;
  const w = Math.max(56, tb[2] * BASE_VF_W);
  const h = Math.max(70, tb[3] * BASE_VF_H);
  const cx = x + w * 0.5;

  // Tailored charcoal/olive street jacket with crisp woven herringbone texture (shows shoulder DoF!).
  c.save();
  c.beginPath();
  c.moveTo(x - w * 0.08, y + h);
  c.quadraticCurveTo(x - w * 0.04, y + h * 0.12, cx - w * 0.18, y + 4);
  c.lineTo(cx + w * 0.18, y + 4);
  c.quadraticCurveTo(x + w * 1.04, y + h * 0.12, x + w * 1.08, y + h);
  c.closePath();
  c.fillStyle = isNight ? "#2f3842" : "#343b42";
  c.fill();
  c.clip();

  // Fine herringbone weave + inner ivory shirt + lapel seams (makes shoulder blur unmistakable).
  c.strokeStyle = isNight ? "rgba(180, 195, 210, 0.16)" : "rgba(225, 230, 235, 0.2)";
  c.lineWidth = 1.2;
  for (let sy = y + 6; sy < y + h; sy += 7) {
    c.beginPath();
    c.moveTo(x - 10, sy);
    c.lineTo(x + w + 10, sy + 4);
    c.stroke();
  }
  c.fillStyle = isNight ? "#cfc6b8" : "#efeae0";
  c.beginPath();
  c.moveTo(cx - w * 0.13, y + 2);
  c.lineTo(cx + w * 0.13, y + 2);
  c.lineTo(cx, y + h * 0.56);
  c.closePath();
  c.fill();

  c.strokeStyle = "#1d2227";
  c.lineWidth = 2.2;
  c.beginPath();
  c.moveTo(cx - w * 0.19, y + 4);
  c.lineTo(cx, y + h * 0.58);
  c.lineTo(cx + w * 0.19, y + 4);
  c.stroke();
  c.restore();
}

function drawSubjectHeadAndEyes(c, g, isNight, ox, oy) {
  const fb = g.faceBox;
  const fw = Math.max(44, fb[2] * BASE_VF_W);
  const fh = Math.max(54, fb[3] * BASE_VF_H);
  const cx = (fb[0] + fb[2] * 0.5) * BASE_VF_W + ox;
  const cy = (fb[1] + fb[3] * 0.52) * BASE_VF_H + oy;
  const rx = fw * 0.48;
  const ry = fh * 0.54;

  // Neck.
  c.fillStyle = isNight ? "#b88a68" : "#d0a17d";
  c.fillRect(cx - rx * 0.34, cy + ry * 0.72, rx * 0.68, ry * 0.58);

  // Back hair silhouette.
  c.fillStyle = "#231d19";
  c.beginPath();
  c.ellipse(cx, cy - ry * 0.14, rx * 1.13, ry * 1.08, 0, 0, Math.PI * 2);
  c.fill();

  // Warm sculpted face oval.
  const skin = c.createRadialGradient(cx - rx * 0.22, cy - ry * 0.2, rx * 0.1, cx, cy, ry * 1.15);
  skin.addColorStop(0, isNight ? "#e0b38f" : "#f2cbb0");
  skin.addColorStop(0.7, isNight ? "#c59472" : "#dfb190");
  skin.addColorStop(1, isNight ? "#9f7254" : "#bf8f6e");
  c.fillStyle = skin;
  c.beginPath();
  c.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
  c.fill();

  // Crisp hair strands across crown/brow (high-frequency optical sharpness cue!).
  c.fillStyle = "#251e1a";
  c.beginPath();
  c.ellipse(cx, cy - ry * 0.68, rx * 1.04, ry * 0.48, 0, Math.PI, Math.PI * 2);
  c.fill();
  c.strokeStyle = "#3c312a";
  c.lineWidth = 1.3;
  for (let i = -7; i <= 7; i++) {
    c.beginPath();
    c.moveTo(cx + i * (rx * 0.11), cy - ry * 1.05);
    c.quadraticCurveTo(cx + i * (rx * 0.12) - 4, cy - ry * 0.72, cx + i * (rx * 0.13), cy - ry * 0.48);
    c.stroke();
  }

  // Eyebrows & dual detailed eyes with dark limbal ring, warm iris spokes & bright catchlight.
  const eyeY = cy - ry * 0.12;
  const eyeDx = rx * 0.38;
  const eyeW = Math.max(7.5, rx * 0.24);
  const eyeH = Math.max(4.4, ry * 0.115);

  for (const dir of [-1, 1]) {
    const ex = cx + dir * eyeDx;
    // Eyebrow.
    c.strokeStyle = "#2a211c";
    c.lineWidth = Math.max(2.1, ry * 0.055);
    c.lineCap = "round";
    c.beginPath();
    c.moveTo(ex - eyeW * 1.05, eyeY - eyeH * 1.75);
    c.quadraticCurveTo(ex, eyeY - eyeH * 2.35, ex + eyeW * 1.05, eyeY - eyeH * 1.65);
    c.stroke();

    // Sclera.
    c.fillStyle = "#f7f4ef";
    c.beginPath();
    c.ellipse(ex, eyeY, eyeW, eyeH, 0, 0, Math.PI * 2);
    c.fill();

    // Iris + fine radial texture + pupil + specular catchlight.
    const ir = eyeH * 0.92;
    c.fillStyle = "#5c3f28";
    c.beginPath();
    c.arc(ex, eyeY, ir, 0, Math.PI * 2);
    c.fill();
    c.strokeStyle = "#8d6846";
    c.lineWidth = 0.85;
    for (let a = 0; a < 6; a++) {
      const ang = (a * Math.PI) / 3;
      c.beginPath();
      c.moveTo(ex + Math.cos(ang) * ir * 0.35, eyeY + Math.sin(ang) * ir * 0.35);
      c.lineTo(ex + Math.cos(ang) * ir * 0.88, eyeY + Math.sin(ang) * ir * 0.88);
      c.stroke();
    }
    c.strokeStyle = "#1c1510";
    c.lineWidth = 1.1;
    c.beginPath();
    c.arc(ex, eyeY, ir, 0, Math.PI * 2);
    c.stroke();

    c.fillStyle = "#110e0c";
    c.beginPath();
    c.arc(ex, eyeY, ir * 0.46, 0, Math.PI * 2);
    c.fill();

    c.fillStyle = "#ffffff";
    c.beginPath();
    c.arc(ex - ir * 0.32, eyeY - ir * 0.32, Math.max(1.3, ir * 0.26), 0, Math.PI * 2);
    c.fill();

    // Upper lash line.
    c.strokeStyle = "#1b1512";
    c.lineWidth = 1.6;
    c.beginPath();
    c.ellipse(ex, eyeY, eyeW * 1.02, eyeH * 1.0, 0, Math.PI * 1.06, Math.PI * 1.94);
    c.stroke();
  }

  // Nose bridge & natural lips.
  c.strokeStyle = "rgba(110, 72, 50, 0.55)";
  c.lineWidth = 1.5;
  c.beginPath();
  c.moveTo(cx - 1, eyeY + eyeH * 0.7);
  c.lineTo(cx - rx * 0.06, cy + ry * 0.24);
  c.lineTo(cx + rx * 0.08, cy + ry * 0.27);
  c.stroke();

  c.strokeStyle = isNight ? "#9e5c52" : "#b56b5f";
  c.lineWidth = Math.max(2.2, ry * 0.06);
  c.beginPath();
  c.moveTo(cx - rx * 0.26, cy + ry * 0.52);
  c.quadraticCurveTo(cx, cy + ry * 0.59, cx + rx * 0.26, cy + ry * 0.52);
  c.stroke();
}

function drawMacroSubject(c, g, ox, oy) {
  // Precision mechanical watch / rangefinder dial at 12 cm macro — fine minute ticks show micro-DoF!
  const cx = g.subjectXy[0] * BASE_VF_W + ox;
  const cy = g.subjectXy[1] * BASE_VF_H + oy;
  const r = 92;

  c.fillStyle = "#46433e";
  c.beginPath();
  c.arc(cx, cy, r + 11, 0, Math.PI * 2);
  c.fill();

  c.fillStyle = "#f6f2e9";
  c.beginPath();
  c.arc(cx, cy, r, 0, Math.PI * 2);
  c.fill();

  c.strokeStyle = "#1b1917";
  for (let i = 0; i < 60; i++) {
    const a = (i / 60) * Math.PI * 2 - Math.PI / 2;
    const major = i % 5 === 0;
    c.lineWidth = major ? 2.4 : 1.1;
    const r0 = major ? r - 16 : r - 9;
    c.beginPath();
    c.moveTo(cx + Math.cos(a) * r0, cy + Math.sin(a) * r0);
    c.lineTo(cx + Math.cos(a) * (r - 3), cy + Math.sin(a) * (r - 3));
    c.stroke();
  }

  c.fillStyle = "#1b1917";
  c.font = "700 13px ui-monospace, monospace";
  c.textAlign = "center";
  c.fillText("GR · 28mm", cx, cy - 26);
  c.font = "500 10px ui-monospace, monospace";
  c.fillText("MACRO 0.12m", cx, cy + 36);

  // Watch hands + vermilion sweep second hand.
  c.strokeStyle = "#171614";
  c.lineWidth = 3.6;
  c.lineCap = "round";
  c.beginPath();
  c.moveTo(cx, cy);
  c.lineTo(cx - 34, cy - 38);
  c.stroke();
  c.lineWidth = 2.6;
  c.beginPath();
  c.moveTo(cx, cy);
  c.lineTo(cx + 52, cy - 30);
  c.stroke();
  c.strokeStyle = "#c83e18";
  c.lineWidth = 1.6;
  c.beginPath();
  c.moveTo(cx - 14, cy + 16);
  c.lineTo(cx + 42, cy - 54);
  c.stroke();
}

function drawPatternSubject(c, patternIdx, ox, oy) {
  const x = 96 + ox;
  const y = 52 + oy;
  const w = 448;
  const h = 376;
  c.fillStyle = "#f2eee6";
  c.fillRect(x, y, w, h);
  c.strokeStyle = "#7c756b";
  c.lineWidth = 3;
  c.strokeRect(x, y, w, h);

  if (patternIdx === 0) {
    // Strictly horizontal Venetian blinds (zero vertical edges!).
    for (let py = y + 10; py < y + h - 8; py += 16) {
      c.fillStyle = "#2b2825";
      c.fillRect(x + 4, py, w - 8, 7);
      c.fillStyle = "#d9d2c5";
      c.fillRect(x + 4, py + 7, w - 8, 3);
    }
  } else if (patternIdx === 1) {
    // High-contrast periodic vertical stripes (triggers repeating-pattern phase aliasing!).
    for (let px = x + 10; px < x + w - 8; px += 18) {
      c.fillStyle = "#201e1c";
      c.fillRect(px, y + 4, 9, h - 8);
    }
  } else {
    // Smooth featureless plaster wall (honest no-lock verification).
    c.fillStyle = "#eae5dc";
    c.fillRect(x + 4, y + 4, w - 8, h - 8);
  }
}

function drawGlassesObstacle(c, g, ox, oy) {
  const fb = g.faceBox;
  const fw = Math.max(44, fb[2] * BASE_VF_W);
  const fh = Math.max(54, fb[3] * BASE_VF_H);
  const cx = (fb[0] + fb[2] * 0.5) * BASE_VF_W + ox;
  const eyeY = (fb[1] + fb[3] * 0.52) * BASE_VF_H + oy - fh * 0.54 * 0.12;
  const dx = fw * 0.48 * 0.39;
  const rw = Math.max(12, fw * 0.19);
  const rh = Math.max(9, fh * 0.13);

  c.strokeStyle = "#1f1b17";
  c.lineWidth = 2.8;
  for (const dir of [-1, 1]) {
    const gx = cx + dir * dx;
    c.beginPath();
    roundedRectPath(c, gx - rw, eyeY - rh, rw * 2, rh * 2, 6);
    c.stroke();
    // Bright specular reflection across eyeglass lens.
    c.strokeStyle = "rgba(255, 255, 255, 0.72)";
    c.lineWidth = 2.0;
    c.beginPath();
    c.moveTo(gx - rw * 0.55, eyeY - rh * 0.65);
    c.lineTo(gx + rw * 0.25, eyeY + rh * 0.65);
    c.stroke();
    c.strokeStyle = "#1f1b17";
    c.lineWidth = 2.8;
  }
  c.beginPath();
  c.moveTo(cx - dx + rw, eyeY - 1);
  c.lineTo(cx + dx - rw, eyeY - 1);
  c.stroke();
}

function drawBranchesObstacle(c, ox) {
  c.strokeStyle = "#3a2e22";
  c.lineWidth = 5.5;
  c.lineCap = "round";
  c.beginPath();
  c.moveTo(-20 + ox * 0.3, 34);
  c.quadraticCurveTo(175 + ox * 0.3, 88, 315 + ox * 0.3, 134);
  c.moveTo(660 + ox * 0.3, 28);
  c.quadraticCurveTo(495 + ox * 0.3, 96, 378 + ox * 0.3, 148);
  c.stroke();

  c.fillStyle = "#4d663c";
  const leaves = [
    [120, 74, -0.4],
    [186, 98, 0.5],
    [252, 118, -0.3],
    [304, 136, 0.4],
    [522, 82, 0.4],
    [454, 112, -0.5],
    [396, 140, 0.3],
  ];
  for (const [lx, ly, rot] of leaves) {
    c.save();
    c.translate(lx + ox * 0.3, ly);
    c.rotate(rot);
    c.beginPath();
    c.ellipse(0, 0, 19, 8, 0, 0, Math.PI * 2);
    c.fill();
    c.restore();
  }
}

function drawFenceObstacle(c, ox, isNight) {
  // Bright galvanized diamond chain-link mesh across the foreground.
  c.save();
  c.strokeStyle = isNight ? "rgba(205, 212, 220, 0.58)" : "rgba(218, 222, 226, 0.72)";
  c.lineWidth = 2.1;
  const step = 62;
  const shift = ((ox * 0.5) % step + step) % step;
  for (let x = -BASE_VF_H - step + shift; x < BASE_VF_W + BASE_VF_H; x += step) {
    c.beginPath();
    c.moveTo(x, 0);
    c.lineTo(x + BASE_VF_H * 0.82, BASE_VF_H);
    c.stroke();
    c.beginPath();
    c.moveTo(x + BASE_VF_H * 0.82, 0);
    c.lineTo(x, BASE_VF_H);
    c.stroke();
  }
  c.restore();
}

function drawGlareObstacle(c, ox) {
  c.save();
  const grad = c.createLinearGradient(80 + ox, 0, 440 + ox, BASE_VF_H);
  grad.addColorStop(0, "rgba(255, 252, 240, 0)");
  grad.addColorStop(0.36, "rgba(255, 252, 240, 0.30)");
  grad.addColorStop(0.44, "rgba(255, 255, 255, 0.46)");
  grad.addColorStop(0.52, "rgba(255, 252, 240, 0.14)");
  grad.addColorStop(1, "rgba(255, 252, 240, 0)");
  c.fillStyle = grad;
  c.fillRect(0, 0, BASE_VF_W, BASE_VF_H);
  c.restore();
}

function drawPassingPole(c, g, isNight) {
  const px = (g.poleX - g.poleHalfW) * BASE_VF_W;
  const pw = Math.max(18, g.poleHalfW * 2 * BASE_VF_W);
  const grad = c.createLinearGradient(px, 0, px + pw, 0);
  grad.addColorStop(0, isNight ? "#24272c" : "#3f464d");
  grad.addColorStop(0.35, isNight ? "#49505a" : "#77818a");
  grad.addColorStop(1, isNight ? "#1c1f24" : "#31363c");
  c.fillStyle = grad;
  c.fillRect(px, 0, pw, BASE_VF_H);
  // Crisp maintenance band on the pole (obvious sharpness tell if AF snaps to pole!).
  c.fillStyle = "#e2b24a";
  c.fillRect(px + 2, 178, pw - 4, 20);
  c.fillStyle = "#1d1c1a";
  c.fillRect(px + 2, 186, pw - 4, 4);
}

function drawEvExposureAndGrain(ctx, w, h, g, sys) {
  // Tone shift for extreme low EV (`-4..+5`) and bright sun (`+14..+15`).
  if (g.ev < 5.0) {
    const darkness = clamp((5.0 - g.ev) / 14.5, 0, 0.62);
    ctx.fillStyle = `rgba(8, 9, 14, ${darkness.toFixed(3)})`;
    ctx.fillRect(0, 0, w, h);
  } else if (g.ev > 13.5) {
    const lift = clamp((g.ev - 13.5) * 0.045, 0, 0.09);
    ctx.fillStyle = `rgba(255, 252, 242, ${lift.toFixed(3)})`;
    ctx.fillRect(0, 0, w, h);
  }

  // Deterministic photon + read noise grain (identical seed for A and B on every frame!).
  const noiseAmp = clamp((8.5 - g.ev) * 5.2, 0, 62) * (sys.stackN > 1 ? 0.82 : 1.0);
  if (noiseAmp < 3.5) return;

  const gw = state.grainCanvas.width;
  const gh = state.grainCanvas.height;
  // Refresh grain buffer once per animation frame (shared across both A & B).
  if (state.grainCanvas._stamp !== state.frameCounter) {
    const img = state.grainCtx.createImageData(gw, gh);
    const d = img.data;
    let s = (Math.imul(state.frameCounter + 1, 2654435761) ^ 1367130551) >>> 0;
    const alpha = Math.min(115, Math.round(noiseAmp * 1.55));
    for (let i = 0; i < d.length; i += 4) {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      const v = (s >>> 24) & 0xff;
      d[i] = v;
      d[i + 1] = v;
      d[i + 2] = Math.min(255, v + 10);
      d[i + 3] = alpha;
    }
    state.grainCtx.putImageData(img, 0, 0);
    state.grainCanvas._stamp = state.frameCounter;
  }
  ctx.save();
  ctx.globalCompositeOperation = "overlay";
  ctx.drawImage(state.grainCanvas, 0, 0, w, h);
  ctx.restore();
}

function drawFocusPeaking(ctx, w, h, g, sys, isPattern, isMacro, isCustom) {
  // Highlights crisp edges on whichever depth planes fall inside the current optical DoF!
  const sx = w / BASE_VF_W;
  const sy = h / BASE_VF_H;
  const peakColor = "rgba(80, 255, 190, 0.92)";
  ctx.save();
  ctx.scale(sx, sy);
  ctx.strokeStyle = peakColor;
  ctx.lineWidth = 2.0;

  if (sys.blurEye <= 1.55) {
    if (isCustom) {
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.ellipse(g.subjectXy[0] * BASE_VF_W, g.subjectXy[1] * BASE_VF_H, 86, 76, 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    } else if (isMacro) {
      ctx.beginPath();
      ctx.arc(g.subjectXy[0] * BASE_VF_W, g.subjectXy[1] * BASE_VF_H, 92, 0, Math.PI * 2);
      ctx.stroke();
    } else if (isPattern && state.patternIdx !== 2) {
      if (state.patternIdx === 0) {
        for (let py = 62; py < 410; py += 32) {
          ctx.beginPath();
          ctx.moveTo(104, py);
          ctx.lineTo(536, py);
          ctx.stroke();
        }
      } else {
        for (let px = 106; px < 536; px += 36) {
          ctx.beginPath();
          ctx.moveTo(px, 58);
          ctx.lineTo(px, 420);
          ctx.stroke();
        }
      }
    } else if (!isPattern) {
      const fb = g.faceBox;
      const cx = (fb[0] + fb[2] * 0.5) * BASE_VF_W;
      const cy = (fb[1] + fb[3] * 0.52) * BASE_VF_H;
      const rx = Math.max(44, fb[2] * BASE_VF_W) * 0.48;
      const ry = Math.max(54, fb[3] * BASE_VF_H) * 0.54;
      ctx.beginPath();
      ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
      ctx.stroke();
      for (const dir of [-1, 1]) {
        ctx.beginPath();
        ctx.ellipse(cx + dir * rx * 0.38, cy - ry * 0.12, rx * 0.24, ry * 0.12, 0, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
  }
  if (sys.blurShoulder <= 1.55 && !isPattern && !isMacro) {
    const tb = g.torsoBox;
    ctx.strokeRect(tb[0] * BASE_VF_W + 6, tb[1] * BASE_VF_H + 6, tb[2] * BASE_VF_W - 12, tb[3] * BASE_VF_H - 10);
  }
  if ((g.obstacleBits & 1) !== 0 && sys.blurFence <= 1.55) {
    for (let x = -240; x < BASE_VF_W + 240; x += 124) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x + BASE_VF_H * 0.82, BASE_VF_H);
      ctx.stroke();
    }
  }
  if ((g.obstacleBits & 16) !== 0 && sys.blurPole <= 1.55) {
    const px = (g.poleX - g.poleHalfW) * BASE_VF_W;
    const pw = Math.max(18, g.poleHalfW * 2 * BASE_VF_W);
    ctx.strokeRect(px, 2, pw, BASE_VF_H - 4);
  }
  if (sys.blurBg <= 1.55 && !isPattern && !isCustom) {
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(0, 58);
    ctx.lineTo(BASE_VF_W, 58);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.restore();
}

function drawPhaseZoneOverlay(ctx, w, h, g, sys) {
  const compact = w < 380;
  ctx.save();
  if (g.phaseAreaPct >= 0.5) {
    const [rx, ry, rw, rh] = g.pdafRect;
    const x = rx * w;
    const y = ry * h;
    const pw = rw * w;
    const ph = rh * h;
    ctx.strokeStyle = "rgba(250, 232, 168, 0.72)";
    ctx.lineWidth = 1.25;
    ctx.setLineDash([5, 4]);
    ctx.strokeRect(x, y, pw, ph);
    ctx.setLineDash([]);

    drawHudTag(
      ctx,
      Math.max(8, x + 5),
      Math.max(8, y + 5),
      `Phase ${Math.round(g.phaseAreaPct)}%`,
      "rgba(18, 17, 15, 0.64)",
      "rgba(252, 238, 184, 0.95)",
      compact,
    );

    // Subtle 3x3 per-zone signed phase defocus dots/numbers inside active ROI.
    if (!compact) {
      const [ax, ay, aw, ah] = sys.roi;
      ctx.font = "600 9px ui-monospace, monospace";
      ctx.textAlign = "center";
      for (let zr = 0; zr < 3; zr++) {
        for (let zc = 0; zc < 3; zc++) {
          const val = sys.zonePhase[zr * 3 + zc];
          if (!Number.isFinite(val)) continue;
          const zx = (ax + ((zc + 0.5) / 3) * aw) * w;
          const zy = (ay + ((zr + 0.5) / 3) * ah) * h;
          ctx.fillStyle =
            Math.abs(val) < 18
              ? "rgba(88, 232, 160, 0.85)"
              : val > 0
                ? "rgba(255, 206, 112, 0.85)"
                : "rgba(130, 198, 255, 0.85)";
          const sign = val >= 0 ? "+" : "";
          ctx.fillText(`${sign}${Math.round(val)}`, zx, zy);
        }
      }
    }
  } else {
    drawHudTag(
      ctx,
      8,
      8,
      "Phase 0% · contrast only",
      "rgba(18, 17, 15, 0.68)",
      "rgba(232, 226, 214, 0.92)",
      compact,
    );
  }
  ctx.restore();
}

function drawMaskHeatmapOverlay(ctx, w, h, sys) {
  if (sys.trackId === 0 && sys.maskObsFrac < 0.01 && sys.maskSubjFrac > 0.95) {
    // Untracked stock/whole-ROI system: show subtle active-zone outline only.
    const [rx, ry, rw, rh] = sys.roi;
    ctx.save();
    ctx.strokeStyle = "rgba(240, 130, 96, 0.72)";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(rx * w, ry * h, rw * w, rh * h);
    ctx.restore();
    return;
  }

  const [rx, ry, rw, rh] = sys.roi;
  const x0 = rx * w;
  const y0 = ry * h;
  const cw = (rw * w) / 16;
  const ch = (rh * h) / 16;

  ctx.save();
  for (let r = 0; r < 16; r++) {
    for (let c = 0; c < 16; c++) {
      const i = r * 16 + c;
      const sw = sys.subjMask[i] / 255;
      const ow = sys.obsMask[i] / 255;
      if (sw >= 0.34 && sw >= ow * 0.92) {
        const a = Math.min(0.42, 0.12 + sw * 0.28);
        ctx.fillStyle = `rgba(46, 212, 138, ${a.toFixed(2)})`;
        ctx.fillRect(x0 + c * cw, y0 + r * ch, cw - 0.5, ch - 0.5);
      } else if (ow > 0.52 && ow > sw) {
        const a = Math.min(0.36, 0.10 + ow * 0.24);
        ctx.fillStyle = `rgba(242, 92, 76, ${a.toFixed(2)})`;
        ctx.fillRect(x0 + c * cw, y0 + r * ch, cw - 0.5, ch - 0.5);
      }
    }
  }
  // Subtle grid border around the masked ROI.
  ctx.strokeStyle = "rgba(46, 212, 138, 0.55)";
  ctx.lineWidth = 1.0;
  ctx.strokeRect(x0, y0, rw * w, rh * h);
  ctx.restore();
}

function drawTrackerXrayOverlay(ctx, w, h, g, sys, sideIdx) {
  const compact = w < 380;
  ctx.save();

  // Secondary outer Person box if distinct from primary Eye/Face box.
  if (sys.personBox[2] > 0.02 && sys.personBox[3] > 0.02 && sys.trackId > 0) {
    const [px, py, pw, ph] = sys.personBox;
    ctx.strokeStyle = "rgba(125, 210, 255, 0.62)";
    ctx.lineWidth = 1.2;
    ctx.setLineDash([3, 3]);
    ctx.strokeRect(px * w, py * h, pw * w, ph * h);
    ctx.setLineDash([]);
  }

  // Primary focus / sticky subject box.
  const box = sys.trackId > 0 && sys.trackBox[2] > 0.01 ? sys.trackBox : sys.roi;
  const bx = box[0] * w;
  const by = box[1] * h;
  const bw = box[2] * w;
  const bh = box[3] * h;

  const isCoasting = sys.trackState === 2;
  const boxCol =
    sys.badge === 2
      ? "#39e091"
      : sys.badge === 3
        ? "#f4685a"
        : isCoasting
          ? "#f7c258"
          : sideIdx === 0
            ? "#f09070"
            : "#74e3b0";

  ctx.strokeStyle = boxCol;
  ctx.lineWidth = 2.0;
  if (isCoasting) ctx.setLineDash([5, 3]);
  drawCornerFrame(ctx, bx, by, bw, bh, isCoasting);
  ctx.setLineDash([]);

  // Predicted motion vector arrow when subject is moving.
  const vx = sys.velXy[0];
  const vy = sys.velXy[1];
  if (Math.hypot(vx, vy) > 0.015 && sys.trackId > 0) {
    const cx = bx + bw * 0.5;
    const cy = by + bh * 0.5;
    const ex = clamp(cx + vx * w * 0.35, 10, w - 10);
    const ey = clamp(cy + vy * h * 0.35, 10, h - 10);
    drawArrow(ctx, cx, cy, ex, ey, "#78d4ff");
  }

  // Compact box label directly above (or below if near top edge).
  let tag = "";
  if (sys.trackId > 0) {
    const kind = TARGET_LABELS[sys.targetKind] || "Subject";
    if (isCoasting) {
      tag = `#${sys.trackId} ${kind} · coast ${Math.round(sys.occludedMs)}ms`;
    } else if (compact) {
      tag = `#${sys.trackId} ${kind} ${Math.round(sys.appSim * 100)}%`;
    } else {
      const sz = sys.sizeEstM > 0.05 ? ` · ~${fmtDist(sys.sizeEstM)}` : "";
      tag = `#${sys.trackId} ${kind} · id ${Math.round(sys.appSim * 100)}%${sz}`;
    }
  } else {
    tag = sys.badge === 2 ? "Zone lock" : sys.badge === 3 ? "Wrong-plane lock" : "Auto zone";
  }
  const tagY = by > 28 ? by - 19 : Math.min(h - 24, by + bh + 4);
  drawHudTag(
    ctx,
    clamp(bx, 6, Math.max(6, w - 185)),
    tagY,
    tag,
    "rgba(16, 15, 14, 0.76)",
    boxCol,
    compact,
  );

  // Mask coverage + gyro whip-pan micro-chip at top-right.
  const topRightParts = [];
  if (sys.trackId > 0) {
    topRightParts.push(
      `${sys.maskSide}×${sys.maskSide} S:${Math.round(sys.maskSubjFrac * 100)}%${
        sys.maskObsFrac > 0.02 ? ` X:${Math.round(sys.maskObsFrac * 100)}%` : ""
      }`,
    );
  }
  if (g.whipPan) {
    topRightParts.push("WHIP-PAN");
  } else if (Math.hypot(g.gyro[0], g.gyro[1]) > 0.55 && !compact) {
    topRightParts.push(`Gyro ${Math.hypot(g.gyro[0], g.gyro[1]).toFixed(1)} rad/s`);
  }
  if (topRightParts.length) {
    drawHudTagRight(
      ctx,
      w - 8,
      8,
      topRightParts.join(" · "),
      g.whipPan ? "rgba(155, 35, 25, 0.86)" : "rgba(16, 15, 14, 0.70)",
      "#f5f2eb",
      compact,
    );
  }
  ctx.restore();
}

function drawBorrowAndShiftOverlay(ctx, w, h, g, sys) {
  const compact = w < 380;
  ctx.save();

  // Cross-zone borrowed inner-phase link(s) from subject box to connected body anchor inside PDAF.
  if (sys.anchors.length > 0) {
    const sx = (sys.roi[0] + sys.roi[2] * 0.5) * w;
    const sy = (sys.roi[1] + sys.roi[3] * 0.5) * h;
    for (let i = 0; i < sys.anchors.length; i++) {
      const a = sys.anchors[i];
      const ax = a.x * w;
      const ay = a.y * h;
      ctx.strokeStyle = "rgba(104, 222, 255, 0.92)";
      ctx.lineWidth = 1.9;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(ax, ay);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = "#68deff";
      ctx.beginPath();
      ctx.arc(ax, ay, 4.5, 0, Math.PI * 2);
      ctx.fill();
      if (i === 0) {
        drawHudTag(
          ctx,
          clamp(ax + 7, 8, w - 135),
          clamp(ay - 9, 28, h - 54),
          `Borrow ${Math.round(a.conf * 100)}%`,
          "rgba(14, 24, 34, 0.82)",
          "#86e5ff",
          compact,
        );
      }
    }
  }

  // Dark multi-frame stacking badge (`Stack k/4`) in low light.
  if (sys.stackN > 1) {
    drawHudTag(
      ctx,
      8,
      h - (sys.shiftMode > 0 ? 58 : 26),
      `Dark stack ${sys.stackK}/${sys.stackN}`,
      "rgba(24, 28, 44, 0.82)",
      "#b7d8ff",
      compact,
    );
  }

  // Live Sensor-Shift Gauge (bottom-left): lateral X/Y + axial ±µm bar vs physical stroke limit.
  if (sys.shiftMode > 0) {
    const gw = compact ? 138 : 172;
    const gh = 30;
    const gx = 8;
    const gy = h - gh - 8;
    ctx.fillStyle = "rgba(16, 15, 14, 0.78)";
    roundedRectPath(ctx, gx, gy, gw, gh, 5);
    ctx.fill();
    ctx.strokeStyle = "rgba(255, 255, 255, 0.16)";
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.font = `600 ${compact ? 9 : 10}px ui-monospace, monospace`;
    ctx.fillStyle = "#f3f0ea";
    ctx.textAlign = "left";
    if (sys.shiftMode === 1) {
      ctx.fillText(
        `X/Y ${sys.shiftXUm >= 0 ? "+" : ""}${sys.shiftXUm.toFixed(1)}, ${sys.shiftYUm.toFixed(1)} µm`,
        gx + 6,
        gy + 12,
      );
      const frac =
        sys.shiftXyLimUm > 0
          ? clamp(Math.hypot(sys.shiftXUm, sys.shiftYUm) / Math.min(40, sys.shiftXyLimUm), 0, 1)
          : 0;
      ctx.fillStyle = "rgba(255,255,255,0.16)";
      ctx.fillRect(gx + 6, gy + 18, gw - 12, 5);
      ctx.fillStyle = "#56d89a";
      ctx.fillRect(gx + 6, gy + 18, (gw - 12) * frac, 5);
    } else {
      const lim = Math.max(1, sys.shiftZLimUm);
      const sign = sys.shiftZUm >= 0 ? "+" : "";
      const ho = sys.coarseHandoffs > 0 && !compact ? ` · H:${sys.coarseHandoffs}` : "";
      ctx.fillText(`Z ${sign}${sys.shiftZUm.toFixed(0)}/±${lim.toFixed(0)}µm${ho}`, gx + 6, gy + 12);
      // Centered bipolar axial stroke gauge.
      const bx = gx + 6;
      const bw = gw - 12;
      const mid = bx + bw * 0.5;
      ctx.fillStyle = "rgba(255,255,255,0.16)";
      ctx.fillRect(bx, gy + 18, bw, 5);
      const norm = clamp(sys.shiftZUm / lim, -1, 1);
      const nearLimit = Math.abs(norm) > 0.85;
      ctx.fillStyle = nearLimit ? "#f3b34c" : "#68deff";
      if (norm >= 0) {
        ctx.fillRect(mid, gy + 18, bw * 0.5 * norm, 5);
      } else {
        ctx.fillRect(mid + bw * 0.5 * norm, gy + 18, -bw * 0.5 * norm, 5);
      }
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(mid - 0.5, gy + 17, 1, 7);
    }
  }
  ctx.restore();
}

function drawFocusCurveOverlay(ctx, w, h, g, sys, curve) {
  const compact = w < 380;
  const pw = compact ? 124 : 162;
  const ph = compact ? 54 : 66;
  const px = w - pw - 8;
  const py = h - ph - 8;
  const maxZ = Math.max(250, g.maxStrokeUm * 0.55, sys.effZUm * 1.25, g.subjectZUm * 1.25);
  const xOf = (z) => px + 6 + clamp(z / maxZ, 0, 1) * (pw - 12);
  const yOf = (v) => py + ph - 12 - clamp(v, 0, 1) * (ph - 26);

  ctx.save();
  ctx.fillStyle = "rgba(15, 14, 13, 0.78)";
  roundedRectPath(ctx, px, py, pw, ph, 6);
  ctx.fill();
  ctx.strokeStyle = "rgba(255, 255, 255, 0.16)";
  ctx.lineWidth = 1;
  ctx.stroke();

  // Distance belief ± 1σ uncertainty band.
  const bx0 = xOf(sys.beliefZUm - sys.beliefSigmaUm);
  const bx1 = xOf(sys.beliefZUm + sys.beliefSigmaUm);
  ctx.fillStyle = "rgba(76, 212, 152, 0.20)";
  ctx.fillRect(bx0, py + 13, Math.max(2, bx1 - bx0), ph - 24);

  // Sampled contrast sharpness curve from WASM.
  if (Array.isArray(curve) && curve.length >= 2) {
    let maxFv = 0.05;
    for (const pt of curve) if (pt[1] > maxFv) maxFv = pt[1];
    ctx.strokeStyle = "rgba(242, 236, 224, 0.85)";
    ctx.lineWidth = 1.35;
    ctx.beginPath();
    curve.forEach((pt, idx) => {
      const cx = xOf(pt[0]);
      const cy = yOf(pt[1] / (maxFv * 1.08));
      if (idx === 0) ctx.moveTo(cx, cy);
      else ctx.lineTo(cx, cy);
    });
    ctx.stroke();
  }

  // Multi-peak phase candidates: chosen (emerald dot) vs rejected fence/stripe alias (coral X).
  for (const pk of sys.peaks) {
    const kx = xOf(pk.zUm);
    const ky = yOf(clamp(pk.score, 0.15, 0.95));
    if (pk.role === 1) {
      ctx.fillStyle = "#3ce092";
      ctx.beginPath();
      ctx.arc(kx, ky, 3.3, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.strokeStyle = "#f47264";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(kx - 3, ky - 3);
      ctx.lineTo(kx + 3, ky + 3);
      ctx.moveTo(kx + 3, ky - 3);
      ctx.lineTo(kx - 3, ky + 3);
      ctx.stroke();
    }
  }

  // Current effective focus needle.
  const fx = xOf(sys.effZUm);
  ctx.strokeStyle = "#f6d36b";
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  ctx.moveTo(fx, py + 13);
  ctx.lineTo(fx, py + ph - 11);
  ctx.stroke();

  ctx.font = `600 ${compact ? 8 : 9}px ui-monospace, monospace`;
  ctx.fillStyle = "rgba(242, 238, 230, 0.88)";
  ctx.textAlign = "left";
  ctx.fillText(
    sys.peaks.length > 1 ? `Peaks (${sys.peaks.length}) · ±${Math.round(sys.beliefSigmaUm)}µm` : `Focus curve · ±${Math.round(sys.beliefSigmaUm)}µm`,
    px + 6,
    py + 10,
  );
  ctx.fillStyle = "rgba(200, 195, 186, 0.72)";
  ctx.fillText("∞", px + 6, py + ph - 3);
  ctx.textAlign = "right";
  ctx.fillText("near", px + pw - 6, py + ph - 3);
  ctx.restore();
}

function drawEvCornerHud(ctx, w, h, g, sys) {
  if (w < 380) return;
  const evSign = g.ev >= 0 ? "+" : "";
  const shutter =
    sys.expMs >= 95
      ? `${(sys.expMs / 1000).toFixed(1)}s`
      : `1/${Math.max(10, Math.round(1000 / Math.max(0.25, sys.expMs)))}`;
  const txt = `f/${g.apertureF.toFixed(1)} · EV ${evSign}${g.ev.toFixed(1)} · ISO ${sys.iso} · ${shutter}`;
  drawHudTagRight(
    ctx,
    w - 8,
    state.overlays.tracker && (sys.trackId > 0 || g.whipPan) ? 28 : 8,
    txt,
    "rgba(16, 15, 14, 0.62)",
    "rgba(238, 234, 226, 0.90)",
    true,
  );
}

// =============================================================================
// Optical Depth-of-Field Distance Scale, Timeline, & Energy Breakdown Canvases
// =============================================================================

const DOF_MIN_M = 0.08;
const DOF_MAX_M = 30.0;

function distToNorm(m) {
  if (!Number.isFinite(m) || m >= DOF_MAX_M) return 1;
  const c = Math.max(DOF_MIN_M, m);
  return Math.log(c / DOF_MIN_M) / Math.log(DOF_MAX_M / DOF_MIN_M);
}

function renderDofScale(canvas, g, sys, sideIdx) {
  const { w, h, dpr } = fitCanvas(canvas, 36);
  const ctx = canvas.getContext("2d");
  const pal = themePalette();
  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const pad = 14;
  const rw = w - pad * 2;
  const xOf = (m) => pad + distToNorm(m) * rw;
  const trackY = 17;

  // In-focus optical Depth-of-Field band (near..far).
  const nx = xOf(sys.dofNearM);
  const fx = xOf(sys.dofFarM);
  ctx.fillStyle = sideIdx === 0 ? pal.dofBandA : pal.dofBandB;
  ctx.fillRect(nx, 5, Math.max(3, fx - nx), 20);
  ctx.strokeStyle = sideIdx === 0 ? pal.accent : pal.ok;
  ctx.lineWidth = 1;
  ctx.strokeRect(nx, 5, Math.max(3, fx - nx), 20);

  // Baseline & distance ticks.
  ctx.strokeStyle = pal.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad, trackY);
  ctx.lineTo(w - pad, trackY);
  ctx.stroke();

  const ticks = w < 380 ? [0.1, 0.5, 2, 10, 30] : [0.1, 0.25, 0.5, 1, 2, 5, 10, 30];
  ctx.font = "500 9.5px ui-monospace, monospace";
  ctx.fillStyle = pal.muted;
  ctx.textAlign = "center";
  for (const tm of ticks) {
    const tx = xOf(tm);
    ctx.beginPath();
    ctx.moveTo(tx, trackY - 3);
    ctx.lineTo(tx, trackY + 3);
    ctx.stroke();
    ctx.fillText(tm >= 30 ? "∞" : tm < 1 ? `${tm}m` : `${tm}m`, tx, h - 4);
  }

  // Hyperfocal `H` marker.
  if (sys.hyperfocalM < DOF_MAX_M) {
    const hx = xOf(sys.hyperfocalM);
    ctx.fillStyle = pal.info;
    ctx.fillRect(hx - 0.75, 6, 1.5, 18);
    ctx.font = "700 8.5px ui-monospace, monospace";
    ctx.fillText("H", hx, 12);
  }

  // Foreground obstacle marker (if active).
  const obsDist = activeObstacleDistance(g);
  if (obsDist !== null) {
    const ox = xOf(obsDist);
    ctx.fillStyle = pal.err;
    ctx.beginPath();
    ctx.moveTo(ox, trackY - 5);
    ctx.lineTo(ox + 4, trackY);
    ctx.lineTo(ox, trackY + 5);
    ctx.lineTo(ox - 4, trackY);
    ctx.closePath();
    ctx.fill();
  }

  // True subject distance ring.
  const sx = xOf(g.subjectM);
  ctx.strokeStyle = pal.ink;
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.arc(sx, trackY, 4.5, 0, Math.PI * 2);
  ctx.stroke();

  // Active focused distance needle.
  const cx = xOf(sys.focusM);
  ctx.fillStyle = sideIdx === 0 ? pal.accent : pal.ok;
  ctx.beginPath();
  ctx.moveTo(cx, 3);
  ctx.lineTo(cx + 4.5, 9);
  ctx.lineTo(cx - 4.5, 9);
  ctx.closePath();
  ctx.fill();
  ctx.fillRect(cx - 1, 8, 2, 17);

  ctx.restore();
}

function renderTimeline() {
  const canvas = $("canvas-timeline");
  const { w, h, dpr } = fitCanvas(canvas, 130);
  const ctx = canvas.getContext("2d");
  const pal = themePalette();
  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const hist = state.history;
  if (hist.length < 2) {
    ctx.restore();
    return;
  }

  const padL = 46;
  const padR = 14;
  const padT = 22;
  const shiftH = 34;
  const mainH = h - padT - shiftH - 18;
  const pw = Math.max(40, w - padL - padR);
  const yDist = (m) => padT + (1 - distToNorm(m)) * mainH;
  const xIdx = (i) => padL + (i / Math.max(1, state.maxHistory - 1)) * pw;

  // Gridlines (log-distance).
  ctx.font = "500 10px ui-monospace, monospace";
  ctx.fillStyle = pal.muted;
  ctx.strokeStyle = pal.border;
  ctx.lineWidth = 1;
  ctx.textAlign = "right";
  for (const dm of [0.15, 0.5, 1.5, 5, 20]) {
    const gy = yDist(dm);
    ctx.beginPath();
    ctx.moveTo(padL, gy);
    ctx.lineTo(padL + pw, gy);
    ctx.stroke();
    ctx.fillText(dm >= 20 ? "∞" : `${dm}m`, padL - 6, gy + 3);
  }

  // System B translucent DoF band.
  ctx.fillStyle = pal.dofBandB;
  ctx.beginPath();
  for (let i = 0; i < hist.length; i++) {
    const x = xIdx(i);
    const y = yDist(hist[i].bFar);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  for (let i = hist.length - 1; i >= 0; i--) {
    ctx.lineTo(xIdx(i), yDist(hist[i].bNear));
  }
  ctx.closePath();
  ctx.fill();

  // True subject distance (dashed ink).
  ctx.strokeStyle = pal.ink;
  ctx.lineWidth = 1.4;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  hist.forEach((p, i) => {
    const x = xIdx(i);
    const y = yDist(p.subj);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.setLineDash([]);

  // System A focus distance (vermilion).
  ctx.strokeStyle = pal.accent;
  ctx.lineWidth = 1.9;
  ctx.beginPath();
  hist.forEach((p, i) => {
    const x = xIdx(i);
    const y = yDist(p.a);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // System B focus distance (emerald).
  ctx.strokeStyle = pal.ok;
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  hist.forEach((p, i) => {
    const x = xIdx(i);
    const y = yDist(p.b);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Bottom sub-strip: axial/lateral sensor-shift displacement (µm).
  const sy0 = padT + mainH + 10;
  const sMid = sy0 + shiftH * 0.5;
  ctx.strokeStyle = pal.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, sMid);
  ctx.lineTo(padL + pw, sMid);
  ctx.stroke();
  ctx.fillStyle = pal.muted;
  ctx.textAlign = "right";
  ctx.fillText("Shift", padL - 6, sMid + 3);

  let maxShift = 20;
  for (const p of hist) maxShift = Math.max(maxShift, Math.abs(p.bShift), Math.abs(p.aShift));
  ctx.strokeStyle = pal.info;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  hist.forEach((p, i) => {
    const x = xIdx(i);
    const y = sMid - clamp(p.bShift / maxShift, -1, 1) * (shiftH * 0.44);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Compact top legend.
  ctx.textAlign = "left";
  ctx.font = "600 10px ui-monospace, monospace";
  const items = [
    ["Subject", pal.ink],
    ["Sys A", pal.accent],
    ["Sys B", pal.ok],
    [`Shift (±${Math.round(maxShift)}µm)`, pal.info],
  ];
  let lx = padL;
  for (const [label, col] of items) {
    if (lx + 90 > w) break;
    ctx.fillStyle = col;
    ctx.fillRect(lx, 8, 10, 3);
    ctx.fillText(label, lx + 14, 13);
    lx += ctx.measureText(label).width + 28;
  }

  ctx.restore();
}

function renderEnergyCanvas(a, b) {
  const canvas = $("canvas-energy");
  const { w, h, dpr } = fitCanvas(canvas, 70);
  const ctx = canvas.getContext("2d");
  const pal = themePalette();
  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const maxMj = Math.max(10, a.totalMj, b.totalMj) * 1.18;
  const cols = [pal.accent, pal.ok, pal.info, pal.muted];
  const padL = 46;
  const barW = Math.max(40, w - padL - 74);

  const rows = [
    { name: "Sys A", s: a, y: 12 },
    { name: "Sys B", s: b, y: 38 },
  ];
  ctx.font = "600 10px ui-monospace, monospace";
  for (const row of rows) {
    ctx.fillStyle = pal.ink;
    ctx.textAlign = "left";
    ctx.fillText(row.name, 8, row.y + 11);
    const parts = [row.s.lensMj, row.s.cpuMj, row.s.coilMj, row.s.idleMj];
    let x = padL;
    for (let i = 0; i < parts.length; i++) {
      const seg = Math.max(0, (parts[i] / maxMj) * barW);
      if (seg > 0.4) {
        ctx.fillStyle = cols[i];
        ctx.fillRect(x, row.y, seg, 14);
        x += seg;
      }
    }
    ctx.fillStyle = pal.secondary;
    ctx.fillText(`${row.s.totalMj.toFixed(0)} mJ`, padL + barW + 6, row.y + 11);
  }

  // Mini color key along bottom.
  const labels = ["Lens", "Chip", "Shift", "Idle"];
  let kx = 8;
  ctx.font = "500 9.5px ui-monospace, monospace";
  for (let i = 0; i < labels.length; i++) {
    ctx.fillStyle = cols[i];
    ctx.fillRect(kx, h - 14, 8, 8);
    ctx.fillStyle = pal.muted;
    ctx.fillText(labels[i], kx + 11, h - 7);
    kx += ctx.measureText(labels[i]).width + 22;
  }

  ctx.restore();
}

// =============================================================================
// Plain-English Telemetry Readouts & 4-Stage Decision Strip
// =============================================================================

function updateSystemDom(suffix, g, sys, sideIdx) {
  const bi = BADGE_INFO[sys.badge] || BADGE_INFO[1];
  const lockEl = $(`lock-${suffix}`);
  lockEl.textContent = bi.label;
  lockEl.dataset.state = bi.state;

  // Honest provenance badge (native X/Y stabilizer, experimental Z-shift, what-if hardware, or ceiling).
  const provEl = $(`prov-${suffix}`);
  if (sys.isCeiling) {
    provEl.hidden = false;
    provEl.dataset.kind = "ceiling";
    provEl.textContent = "Diagnostic ceiling";
    provEl.title = "Uses perfect true-subject weights as an upper-bound reference (not a camera algorithm).";
  } else if (sys.shiftProv === 1) {
    provEl.hidden = false;
    provEl.dataset.kind = "native";
    provEl.textContent = "Built-in X/Y IBIS";
    provEl.title = "Uses this camera body's real X/Y sensor-shift stabilizer hardware.";
  } else if (sys.shiftProv === 2) {
    provEl.hidden = false;
    provEl.dataset.kind = "exp";
    provEl.textContent = "Experimental Z-shift";
    provEl.title = "Simulates adding axial (±µm) back-focus sensor motion with strict stroke and coil-power limits.";
  } else if (sys.shiftProv === 3) {
    provEl.hidden = false;
    provEl.dataset.kind = "whatif";
    provEl.textContent = "What-if hardware";
    provEl.title = "This camera body has a fixed sensor; simulating what-if sensor-shift hardware with real coil power billed.";
  } else if (sys.shiftProv === 4) {
    provEl.hidden = false;
    provEl.dataset.kind = "locked";
    provEl.textContent = "Shift locked off";
    provEl.title = "Sensor shift is locked off in Custom camera tweaks.";
  } else {
    provEl.hidden = true;
  }

  // Optical DoF caption.
  const dofSpan =
    !Number.isFinite(sys.dofFarM) || sys.dofFarM >= 900
      ? `${fmtDist(sys.dofNearM)}–∞`
      : `${fmtDist(sys.dofNearM)}–${fmtDist(sys.dofFarM)} (${fmtThickness(sys.dofFarM - sys.dofNearM)})`;
  $(`dof-text-${suffix}`).textContent =
    `Focused ${fmtDist(sys.focusM)} · Sharp ${dofSpan} · Blur ${sys.cocUm.toFixed(1)} µm (${sys.cocSensorPx.toFixed(1)} px) · H ${fmtDist(sys.hyperfocalM)}`;

  // 4-metric live row.
  $(`m-sharp-${suffix}`).textContent = `${Math.round(sys.sharpPct)}%`;
  $(`m-lock-${suffix}`).textContent =
    sys.lockMs >= 0
      ? `${Math.round(sys.lockMs)} ms`
      : state.shootingMode === 1
        ? "Live"
        : "—";
  $(`m-energy-${suffix}`).textContent = `${sys.totalMj.toFixed(0)} mJ`;
  $(`m-bat-${suffix}`).textContent = `${Math.round(sys.estShots)} / ${Math.round(g.ratedShots)}`;

  // Plain-English 1-line "why it made this move" + 4-stage live status pills.
  $(`why-${suffix}`).textContent = explainReason(g, sys, sideIdx);
  $(`st1-${suffix}`).textContent = `1. Power: ${WAKE_LABELS[sys.wakeCode] || "Active"}`;
  const trackSummary =
    sys.trackId > 0
      ? `${TARGET_LABELS[sys.targetKind]} #${sys.trackId} (${TRACK_STATE_LABELS[sys.trackState]})`
      : "Unmasked zone";
  $(`st2-${suffix}`).textContent = `2. Track: ${trackSummary}`;
  const shiftSuffix = sys.shiftMode > 0 ? ` + ${SHIFT_SHORT[sys.shiftMode]}` : "";
  $(`st3-${suffix}`).textContent = `3. Optics: ${FUSION_LABELS[sys.fusionCode] || "Phase"}${shiftSuffix}`;
  $(`st4-${suffix}`).textContent = `4. Lock: ${Math.round(sys.lockConfPct)}% · ${sys.cpuMs.toFixed(1)}ms · ${AFC_LABELS[sys.afcCode] || ""}`;
}

function explainReason(g, sys) {
  if (sys.badge === 0) {
    return "Sleeping at 0 mW until you lift the camera or half-press the shutter.";
  }
  if (sys.badge === 5) {
    return `Too dark or urgent for optical lock — jumped cleanly to ${fmtDist(sys.focusM)} snap distance.`;
  }
  if (sys.badge === 4) {
    return g.unfocusable
      ? "Blank surface with zero detail — honestly reported no-lock instead of faking a green beep."
      : "Light too weak for confident lock — held honest warning instead of hunting blindly.";
  }
  if (sys.badge === 3) {
    return `Beeped green at ${fmtDist(sys.focusM)} while subject is at ${fmtDist(g.subjectM)} (snapped to foreground clutter or false peak).`;
  }
  const shiftTail =
    sys.shiftMode === 3
      ? ` (sensor Z ${sys.shiftZUm >= 0 ? "+" : ""}${sys.shiftZUm.toFixed(0)} µm${sys.coarseHandoffs ? `, ${sys.coarseHandoffs} lens handoff` : ""})`
      : sys.shiftMode === 2
        ? " (±20 µm sensor step gave first-move direction)"
        : sys.shiftMode === 1 && sys.ibisActive
          ? " (X/Y sensor shift steadied & sampled horizontal edges)"
          : "";
  switch (sys.reasonCode) {
    case 2:
      return `Rejected foreground clutter (${Math.round(sys.maskObsFrac * 100)}% of window ignored) and focused on subject at ${fmtDist(sys.focusM)}${shiftTail}.`;
    case 3:
      return `Spotted repeating-pattern twin peaks — checked and rejected false match before locking${shiftTail}.`;
    case 4:
      return `Subject outside phase zone — borrowed phase from connected body inside zone, then verified sharpness${shiftTail}.`;
    case 5:
      return `Verified true sharpness peak at ${fmtDist(sys.focusM)} without hunting${shiftTail}.`;
    case 6:
      return `Outside phase coverage — read two-frame blur direction toward ${fmtDist(sys.focusM)}${shiftTail}.`;
    case 7:
      return `Stacked ${sys.stackN} dim frames (EV ${g.ev.toFixed(1)}) to recover clean focus at ${fmtDist(sys.focusM)}${shiftTail}.`;
    case 8:
      return `Held tracked subject distance across camera reframe (gyro tilt compensated)${shiftTail}.`;
    case 9:
      return `Used tracked face/body size (~${fmtDist(sys.sizeEstM)}) for fast initial approach, waiting on optics to lock.`;
    case 10:
      return "Low optical detail this frame — holding steady without visible focus breathing.";
    case 11:
      return `Foreground obstacle crossed subject — coasting ${Math.round(sys.occludedMs)} ms on tracked motion instead of snapping to it.`;
    case 12:
      return `Unmasked zone grabbed strongest nearby phase edge toward ${fmtDist(sys.focusM)} (subject at ${fmtDist(g.subjectM)}).`;
    case 13:
      return `Sweeping lens by contrast toward ${fmtDist(sys.focusM)}${sys.reversals ? ` (${sys.reversals} direction reversals)` : ""}.`;
    default:
      return `Direct phase jump to ${fmtDist(sys.focusM)} (subject at ${fmtDist(g.subjectM)})${shiftTail}.`;
  }
}

function updateTopReadouts(g, a, b) {
  $("scene-spec-note").textContent = `Subject ${fmtDist(g.subjectM)} · ${SCENE_SHORT[state.sceneIdx]}`;
  const evSign = g.ev >= 0 ? "+" : "";
  $("out-ev").textContent = `EV ${evSign}${g.ev.toFixed(1)}`;
  if (state.evOverride === null) {
    $("slider-ev").value = String((Math.round(g.ev * 2) / 2).toFixed(1));
  }
  for (const btn of document.querySelectorAll("[data-ev]")) {
    const target = Number(btn.dataset.ev);
    btn.dataset.active =
      state.evOverride !== null && Math.abs(state.evOverride - target) < 0.26 ? "true" : "false";
  }

  // Prominent optical DoF summary under the aperture slider (based on System B).
  const span =
    !Number.isFinite(b.dofFarM) || b.dofFarM >= 900
      ? `${fmtDist(b.dofNearM)} to ∞`
      : fmtThickness(Math.max(0, b.dofFarM - b.dofNearM));
  $("dof-summary").textContent = `Sharp depth: ${span} · H ${fmtDist(b.hyperfocalM)}`;

  // Sync obstacle chips with current scene flags.
  for (const btn of document.querySelectorAll("[data-obstacle]")) {
    const bit = Number(btn.dataset.obstacle);
    btn.setAttribute("aria-pressed", (g.obstacleBits & bit) !== 0 ? "true" : "false");
  }
  state.obstacleBits = g.obstacleBits & 0x0f;

  // Keep subject distance slider synced when not actively dragging it.
  if (document.activeElement !== $("slider-subj-dist")) {
    $("out-subj-dist").textContent = fmtDist(g.subjectM);
    const norm = Math.log(clamp(g.subjectM, 0.08, 12) / 0.08) / Math.log(12 / 0.08);
    $("slider-subj-dist").value = String(Math.round(clamp(norm, 0, 1) * 100));
  }

  $("energy-detail").textContent =
    `Sys B: lens ${b.lensMj.toFixed(1)} · chip ${b.cpuMj.toFixed(1)} · shift ${b.coilMj.toFixed(1)} · idle ${b.idleMj.toFixed(1)} mJ (${Math.round(b.estShots)} shots/charge vs ${Math.round(a.estShots)} on A).`;
  $("timeline-readout").textContent = `${(g.timeMs / 1000).toFixed(2)} s${state.slowMo ? " · 0.25×" : ""}`;
}

// =============================================================================
// 1:1 Shutter Capture Loupe & 100-Shot Paired Benchmark Card
// =============================================================================

function captureLoupe() {
  if (!state.wasm) return;
  state.wasm.lab_full_press();
  const data = sampleAndRender(true);
  const { g, a, b } = data;

  const card = $("loupe-card");
  card.hidden = false;
  $("loupe-subtitle").textContent =
    `Captured at f/${g.apertureF.toFixed(1)}, EV ${g.ev >= 0 ? "+" : ""}${g.ev.toFixed(1)} · Subject at ${fmtDist(g.subjectM)} (2.4× optical crop).`;

  // Render clean overlay-free frames into a scratch canvas and crop 1:1 around the subject eye/center.
  const scratch = document.createElement("canvas");
  scratch.width = BASE_VF_W;
  scratch.height = BASE_VF_H;

  for (const [sys, lid, cid, label] of [
    [a, "loupe-a", "loupe-cap-a", `System A (${presetLabel(state.presetA, false)})`],
    [b, "loupe-b", "loupe-cap-b", `System B (${presetLabel(state.presetB, state.bCustom)})`],
  ]) {
    renderViewfinder(scratch, g, sys, [], 0, false);
    const lc = $(lid);
    const { w, h, dpr } = fitCanvas(lc, 120);
    const lctx = lc.getContext("2d");
    lctx.save();
    lctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const cropW = scratch.width * 0.34;
    const cropH = cropW * (h / w);
    const sx = clamp(g.subjectXy[0] * scratch.width - cropW * 0.5, 0, scratch.width - cropW);
    const sy = clamp(g.subjectXy[1] * scratch.height - cropH * 0.5, 0, scratch.height - cropH);
    lctx.drawImage(scratch, sx, sy, cropW, cropH, 0, 0, w, h);

    // Subtle center reticle.
    lctx.strokeStyle = "rgba(255,255,255,0.45)";
    lctx.lineWidth = 1;
    lctx.strokeRect(w * 0.5 - 14, h * 0.5 - 14, 28, 28);
    lctx.restore();

    const verdict =
      sys.sharpPct >= 88 ? "Pin-sharp" : sys.sharpPct >= 70 ? "Acceptably sharp" : "Out of focus";
    $(cid).textContent =
      `${label}: ${verdict} (${Math.round(sys.sharpPct)}%) · Focused ${fmtDist(sys.focusM)} · Blur ${sys.cocUm.toFixed(1)} µm (${sys.cocSensorPx.toFixed(1)} px)`;
  }
}

function runHundredShotTest() {
  if (!state.wasm) return;
  const btn = $("btn-run-batch");
  const allScenes = $("select-batch-scope").value === "all" ? 1 : 0;
  btn.textContent = "Running 100 shots…";
  btn.disabled = true;

  // Yield a micro-frame so button feedback renders cleanly, then execute synchronously in WASM.
  requestAnimationFrame(() => {
    const t0 = performance.now();
    const len = state.wasm.lab_run_batch(100, allScenes, state.lastBatchSeed);
    const report = readJsonFromWasm(len);
    const elapsedMs = performance.now() - t0;
    btn.textContent = "Run 100-Shot Test";
    btn.disabled = false;
    renderBatchReport(report, elapsedMs);
  });
}

function renderBatchReport(rep, elapsedMs) {
  const card = $("batch-card");
  card.hidden = false;
  const cam = state.cameras[state.cameraIdx];
  const scopeTxt = rep.allScenes ? "all 8 scenes" : SCENE_SHORT[state.sceneIdx];
  const nameA = presetLabel(state.presetA, false);
  const nameB = presetLabel(state.presetB, state.bCustom);

  $("th-batch-a").textContent = `A · ${nameA}`;
  $("th-batch-b").textContent = `B · ${nameB}`;
  $("batch-subtitle").textContent =
    `${rep.trials} paired photos on ${cam ? cam.name : "camera"} (${scopeTxt}, f/${state.apertureF.toFixed(1)}, ${SHOOT_SHORT[state.shootingMode]}, ${BAT_SHORT[state.batteryMode]}) — finished in ${Math.round(elapsedMs)} ms.`;

  const a = rep.a;
  const b = rep.b;
  const totalViol = a.safetyViolations + b.safetyViolations;
  const pill = $("batch-safety-pill");
  if (totalViol === 0) {
    delete pill.dataset.bad;
    pill.textContent = "0 stroke / speed / coil-limit violations";
  } else {
    pill.dataset.bad = "true";
    pill.textContent = `${totalViol} hardware violations`;
  }

  const rows = [
    { label: "Sharp photos (out of 100)", av: a.sharpPer100, bv: b.sharpPer100, unit: " / 100", dir: 1, dec: 1 },
    { label: "Pin-sharp photos (out of 100)", av: a.pinSharpPer100, bv: b.pinSharpPer100, unit: " / 100", dir: 1, dec: 1 },
    { label: "Typical lock time (median)", av: a.medianLockMs, bv: b.medianLockMs, unit: " ms", dir: -1, dec: 0 },
    { label: "Slowest 5% lock time", av: a.slowLockMs, bv: b.slowLockMs, unit: " ms", dir: -1, dec: 0 },
    { label: "False green locks (blurry photo)", av: a.falseGreenPer100, bv: b.falseGreenPer100, unit: " / 100", dir: -1, dec: 1 },
    { label: "Visible back-and-forth hunts", av: a.huntsPer100, bv: b.huntsPer100, unit: " / 100", dir: -1, dec: 1 },
    { label: "Wrong-way first focus moves", av: a.wrongFirstStepPer100, bv: b.wrongFirstStepPer100, unit: " / 100", dir: -1, dec: 1 },
    { label: "Foreground obstacle / wrong-subject snaps", av: a.obstacleSnapsPer100 + a.wrongSubjectPer100, bv: b.obstacleSnapsPer100 + b.wrongSubjectPer100, unit: " / 100", dir: -1, dec: 1 },
    { label: "Honest warning on blank/dark scenes", av: a.honestFallbackPer100, bv: b.honestFallbackPer100, unit: "%", dir: 0, dec: 0 },
    { label: "Total focus energy per photo", av: a.totalMj, bv: b.totalMj, unit: " mJ", dir: -1, dec: 1 },
    { label: "  · Lens motor / AF chip / Shift coils", custom: [
      `${a.lensMotorMj.toFixed(0)} / ${a.computeMj.toFixed(0)} / ${a.coilMj.toFixed(1)} mJ`,
      `${b.lensMotorMj.toFixed(0)} / ${b.computeMj.toFixed(0)} / ${b.coilMj.toFixed(1)} mJ`,
      b.coilMj > 0.05 ? `+${(b.coilMj - a.coilMj).toFixed(1)} mJ coil` : "0 mJ coil",
    ]},
    { label: `Battery life (rated ${Math.round(b.ratedShots)} shots/charge)`, av: a.estShots, bv: b.estShots, unit: " shots", dir: 1, dec: 1 },
    { label: "Peak axial sensor shift & lens handoffs", custom: [
      `±${a.peakAxialUm.toFixed(0)} µm · ${a.coarseHandoffs} handoffs`,
      `±${b.peakAxialUm.toFixed(0)} µm · ${b.coarseHandoffs} handoffs`,
      `${a.safetyViolations + b.safetyViolations} violations`,
    ]},
  ];

  const tbody = $("batch-tbody");
  tbody.textContent = "";
  for (const r of rows) {
    const tr = document.createElement("tr");
    const td0 = document.createElement("td");
    td0.textContent = r.label;
    tr.appendChild(td0);

    if (r.custom) {
      for (let i = 0; i < 3; i++) {
        const td = document.createElement("td");
        td.textContent = r.custom[i];
        if (i === 2) td.className = "delta-neutral";
        tr.appendChild(td);
      }
    } else {
      const tdA = document.createElement("td");
      tdA.textContent = `${r.av.toFixed(r.dec)}${r.unit}`;
      const tdB = document.createElement("td");
      tdB.textContent = `${r.bv.toFixed(r.dec)}${r.unit}`;
      const tdD = document.createElement("td");
      const diff = r.bv - r.av;
      const sign = diff > 0 ? "+" : "";
      if (Math.abs(diff) < (r.dec === 0 ? 0.5 : 0.05)) {
        tdD.textContent = "Same";
        tdD.className = "delta-neutral";
      } else {
        tdD.textContent = `${sign}${diff.toFixed(r.dec)}${r.unit}`;
        if (r.dir === 0) {
          tdD.className = "delta-neutral";
        } else {
          tdD.className = diff * r.dir > 0 ? "delta-good" : "delta-bad";
        }
      }
      tr.append(tdA, tdB, tdD);
    }
    tbody.appendChild(tr);
  }

  const ceilingNote =
    a.diagnosticCeiling || b.diagnosticCeiling
      ? " Note: Perfect-Mask Ceiling uses oracle subject weights as a diagnostic upper bound only."
      : "";
  $("batch-footnote").textContent =
    `Deterministic seed ${rep.seed} · Standby billed: A ${a.standbyMj.toFixed(1)} mJ vs B ${b.standbyMj.toFixed(1)} mJ per photo.${ceilingNote}`;
}

// =============================================================================
// Local Photo Drop/Upload & Live Webcam (100% in-browser, zero network)
// =============================================================================

function uploadCustomSourceToWasm(source) {
  if (!state.wasm || !source) return;
  const c = state.webcamFeedCtx;
  drawCoverSource(c, source, LV_W, LV_H, 0, 0);
  const rgba = c.getImageData(0, 0, LV_W, LV_H).data;
  const ptr = state.wasm.lab_upload_ptr();
  const dst = new Uint8Array(state.mem.buffer, ptr, LV_RGB_BYTES);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    dst[j] = rgba[i];
    dst[j + 1] = rgba[i + 1];
    dst[j + 2] = rgba[i + 2];
  }
  state.wasm.lab_set_custom_rgb(LV_RGB_BYTES);
}

function handlePhotoFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  stopWebcam(false);
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    URL.revokeObjectURL(url);
    state.customImage = img;
    uploadCustomSourceToWasm(img);
    state.wasm.lab_half_press(1);
    $("btn-clear-source").hidden = false;
    $("source-badge").hidden = false;
    $("source-badge").textContent = "Local photo (on-device)";
    sampleAndRender(true);
  };
  img.onerror = () => URL.revokeObjectURL(url);
  img.src = url;
}

async function toggleWebcam() {
  if (state.webcamStream) {
    clearCustomSource();
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    $("source-badge").hidden = false;
    $("source-badge").textContent = "Camera unavailable in this browser";
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });
    state.customImage = null;
    state.webcamStream = stream;
    const vid = document.createElement("video");
    vid.srcObject = stream;
    vid.muted = true;
    vid.playsInline = true;
    await vid.play();
    state.webcamVideo = vid;
    $("btn-webcam").setAttribute("aria-pressed", "true");
    $("btn-clear-source").hidden = false;
    $("source-badge").hidden = false;
    $("source-badge").textContent = "Live camera (on-device)";
    uploadCustomSourceToWasm(vid);
    state.wasm.lab_half_press(1);
  } catch {
    $("source-badge").hidden = false;
    $("source-badge").textContent = "Camera permission declined";
  }
}

function stopWebcam(resetBtn = true) {
  if (state.webcamStream) {
    for (const t of state.webcamStream.getTracks()) t.stop();
    state.webcamStream = null;
  }
  state.webcamVideo = null;
  if (resetBtn) $("btn-webcam").setAttribute("aria-pressed", "false");
}

function clearCustomSource() {
  stopWebcam(true);
  state.customImage = null;
  $("input-photo").value = "";
  $("btn-clear-source").hidden = true;
  $("source-badge").hidden = true;
  if (state.wasm) {
    state.wasm.lab_clear_custom_rgb();
    resetHistory();
    sampleAndRender(true);
  }
}

// =============================================================================
// Event Wiring, Pointer Manipulation & Keyboard Shortcuts
// =============================================================================

function syncBSwitchesFromPreset(presetIdx) {
  const t = PRESET_TOGGLES[presetIdx] || PRESET_TOGGLES[5];
  $("tog-tracking").checked = t.track;
  $("select-mask-grid").value = String(t.grid);
  $("tog-phase").checked = t.phase;
  $("tog-cross-zone").checked = t.cross;
  $("tog-contrast").checked = t.contrast;
  $("tog-dark-stack").checked = t.dark;
  $("tog-anti-stripe").checked = t.stripe;
  $("select-sensor-shift").value = String(t.shift);
  updateMaskGridNote();
  updateShiftNotes();
  updateBConfigSummary();
  updateModelStatusText();
}

function updateMaskGridNote() {
  const g = Number($("select-mask-grid").value) || 0;
  $("mask-grid-note").textContent = ["256 tiles", "64 tiles", "16 tiles"][g] || "256 tiles";
}

function updateBConfigSummary() {
  $("b-config-summary").textContent = presetLabel(state.presetB, state.bCustom);
}

function updateModeSummary() {
  $("mode-summary").textContent = `${SHOOT_SHORT[state.shootingMode]} · ${BAT_SHORT[state.batteryMode]}`;
}

function applyBToggle(toggleId, val) {
  if (!state.wasm) return;
  state.bCustom = true;
  state.wasm.lab_set_b_toggle(toggleId, val);
  updateMaskGridNote();
  updateShiftNotes();
  updateBConfigSummary();
  updateModelStatusText();
  resetHistory();
  sampleAndRender(true);
}

function selectScene(idx) {
  const s = clamp(idx, 0, 7);
  state.sceneIdx = s;
  $("select-scene").value = String(s);
  $("pattern-group").hidden = s !== 7;
  // Auto-switch Continuous on Scene 5 (Walking + Passing Pole) for effortless discovery.
  if (s === 4 && state.shootingMode === 0) {
    state.shootingMode = 1;
    $("select-shooting-mode").value = "1";
    state.wasm.lab_set_shooting_mode(1);
    updateModeSummary();
  }
  state.evOverride = null;
  state.wasm.lab_set_ev(0, 0);
  state.wasm.lab_set_scene(s);
  resetHistory();
  sampleAndRender(true);
}

function setTheme(theme) {
  state.theme = theme === "dark" ? "dark" : "light";
  const root = document.documentElement;
  if (state.theme === "dark") {
    root.dataset.theme = "dark";
  } else {
    delete root.dataset.theme;
  }
  const btn = $("btn-theme");
  const isDark = state.theme === "dark";
  btn.setAttribute("aria-pressed", isDark ? "true" : "false");
  btn.textContent = isDark ? "Light" : "Dark";
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute("content", isDark ? "#12110f" : "#faf9f7");
  try {
    localStorage.setItem("gr-af-lab-theme", state.theme);
  } catch {
    // Storage disabled; ignore.
  }
  if (state.lastData) renderAll(state.lastData);
}

function wireControls() {
  // Restore saved theme or keep default gallery light.
  try {
    const saved = localStorage.getItem("gr-af-lab-theme");
    if (saved === "dark") setTheme("dark");
  } catch {
    // Ignore.
  }

  // Auto-collapse secondary drawers on narrow mobile screens to keep viewfinders front-and-center.
  if (window.innerWidth <= 700) {
    $("details-modes").open = false;
  }

  $("btn-theme").addEventListener("click", () => {
    setTheme(state.theme === "dark" ? "light" : "dark");
  });

  // Shortcuts dialog.
  const dlg = $("dialog-shortcuts");
  $("btn-shortcuts").addEventListener("click", () => {
    if (dlg.showModal) dlg.showModal();
  });
  $("btn-close-shortcuts").addEventListener("click", () => dlg.close());
  dlg.addEventListener("click", (e) => {
    if (e.target === dlg) dlg.close();
  });

  // Camera & scene selectors.
  $("select-camera").addEventListener("change", (e) => {
    const idx = Number(e.target.value) || 0;
    state.wasm.lab_set_camera(idx);
    syncCameraControlsFromProfile(idx);
    resetHistory();
    sampleAndRender(true);
  });

  $("select-scene").addEventListener("change", (e) => {
    selectScene(Number(e.target.value) || 0);
  });

  // First-class Aperture (DoF) slider + Lens default button.
  $("slider-aperture").addEventListener("input", (e) => {
    state.apertureF = Number(e.target.value) || 2.8;
    state.apertureCustom = true;
    $("out-aperture").textContent = `f/${state.apertureF.toFixed(1)}`;
    pushHardwareToWasm();
  });
  $("btn-aperture-native").addEventListener("click", () => {
    const cam = state.cameras[state.cameraIdx];
    if (!cam) return;
    state.apertureF = cam.minF;
    state.apertureCustom = false;
    $("slider-aperture").value = cam.minF.toFixed(1);
    $("out-aperture").textContent = `f/${cam.minF.toFixed(1)}`;
    pushHardwareToWasm();
  });

  // First-class EV slider + quick lighting presets + scene auto.
  $("slider-ev").addEventListener("input", (e) => {
    const ev = Number(e.target.value);
    state.evOverride = ev;
    state.wasm.lab_set_ev(ev, 1);
    sampleAndRender(true);
  });
  for (const btn of document.querySelectorAll("[data-ev]")) {
    btn.addEventListener("click", () => {
      const ev = Number(btn.dataset.ev);
      state.evOverride = ev;
      $("slider-ev").value = String(ev);
      state.wasm.lab_set_ev(ev, 1);
      sampleAndRender(true);
    });
  }
  $("btn-ev-scene").addEventListener("click", () => {
    state.evOverride = null;
    state.wasm.lab_set_ev(0, 0);
    sampleAndRender(true);
  });

  // Obstacles & pattern variants.
  for (const btn of document.querySelectorAll("[data-obstacle]")) {
    btn.addEventListener("click", () => {
      const bit = Number(btn.dataset.obstacle);
      const next = state.obstacleBits ^ bit;
      state.obstacleBits = next;
      state.wasm.lab_set_obstacles(next);
      resetHistory();
      sampleAndRender(true);
    });
  }
  for (const btn of document.querySelectorAll("[data-pattern]")) {
    btn.addEventListener("click", () => {
      const p = Number(btn.dataset.pattern) || 0;
      state.patternIdx = p;
      for (const b of document.querySelectorAll("[data-pattern]")) {
        b.setAttribute("aria-pressed", Number(b.dataset.pattern) === p ? "true" : "false");
      }
      state.wasm.lab_set_pattern(p);
      resetHistory();
      sampleAndRender(true);
    });
  }

  // Local photo & webcam controls + drag-and-drop on either viewfinder.
  $("input-photo").addEventListener("change", (e) => {
    const f = e.target.files && e.target.files[0];
    if (f) handlePhotoFile(f);
  });
  $("btn-webcam").addEventListener("click", () => toggleWebcam());
  $("btn-clear-source").addEventListener("click", () => clearCustomSource());

  // Custom hardware drawer sliders.
  $("slider-phase-area").addEventListener("input", (e) => {
    state.phaseAreaPct = Number(e.target.value) || 0;
    state.phaseCustom = true;
    $("out-phase-area").textContent = `${state.phaseAreaPct}%`;
    pushHardwareToWasm();
  });
  $("slider-motor-speed").addEventListener("input", (e) => {
    state.motorScale = Number(e.target.value) || 1;
    $("out-motor-speed").textContent = `${state.motorScale.toFixed(2)}×`;
    pushHardwareToWasm();
  });
  $("select-shift-cap").addEventListener("change", (e) => {
    state.shiftCap = Number(e.target.value) || 0;
    pushHardwareToWasm();
  });
  $("slider-subj-dist").addEventListener("input", (e) => {
    const norm = (Number(e.target.value) || 0) / 100;
    const dist = 0.08 * Math.pow(12 / 0.08, norm);
    $("out-subj-dist").textContent = fmtDist(dist);
    state.wasm.lab_drag_subject(-1, -1, dist);
    sampleAndRender(true);
  });
  $("btn-hw-reset").addEventListener("click", () => {
    state.wasm.lab_set_camera(state.cameraIdx);
    syncCameraControlsFromProfile(state.cameraIdx);
    resetHistory();
    sampleAndRender(true);
  });

  // Transport controls.
  $("btn-half-press").addEventListener("click", () => {
    state.wasm.lab_half_press(1);
    if (state.paused) {
      state.wasm.lab_step(1000 / 60);
    }
    sampleAndRender(true);
  });
  $("btn-shutter").addEventListener("click", () => captureLoupe());
  $("btn-close-loupe").addEventListener("click", () => {
    $("loupe-card").hidden = true;
  });
  $("btn-slowmo").addEventListener("click", () => {
    state.slowMo = !state.slowMo;
    $("btn-slowmo").setAttribute("aria-pressed", state.slowMo ? "true" : "false");
  });
  $("btn-pause").addEventListener("click", () => {
    state.paused = !state.paused;
    $("btn-pause").setAttribute("aria-pressed", state.paused ? "true" : "false");
    $("btn-pause").textContent = state.paused ? "Resume" : "Pause";
  });
  $("btn-whip-pan").addEventListener("click", () => {
    state.wasm.lab_trigger_whip_pan();
    sampleAndRender(true);
  });
  $("btn-reset").addEventListener("click", () => {
    state.wasm.lab_reset();
    resetHistory();
    sampleAndRender(true);
  });
  $("btn-run-batch").addEventListener("click", () => runHundredShotTest());
  $("btn-close-batch").addEventListener("click", () => {
    $("batch-card").hidden = true;
  });

  // Pointer mode tools.
  for (const btn of document.querySelectorAll("[data-tool]")) {
    btn.addEventListener("click", () => {
      state.tool = btn.dataset.tool;
      for (const b of document.querySelectorAll("[data-tool]")) {
        b.setAttribute("aria-pressed", b.dataset.tool === state.tool ? "true" : "false");
      }
    });
  }

  // Mobile pane switcher.
  for (const btn of document.querySelectorAll("[data-pane]")) {
    btn.addEventListener("click", () => {
      state.paneMode = btn.dataset.pane;
      $("vf-grid").dataset.pane = state.paneMode;
      for (const b of document.querySelectorAll("[data-pane]")) {
        b.setAttribute("aria-pressed", b.dataset.pane === state.paneMode ? "true" : "false");
      }
      if (state.lastData) renderAll(state.lastData);
    });
  }

  // Debug & X-ray overlay toggles.
  for (const btn of document.querySelectorAll("[data-overlay]")) {
    btn.addEventListener("click", () => {
      const k = btn.dataset.overlay;
      state.overlays[k] = !state.overlays[k];
      btn.setAttribute("aria-pressed", state.overlays[k] ? "true" : "false");
      if (k === "curve" && state.overlays.curve) refreshCurves();
      if (state.lastData) renderAll(state.lastData);
    });
  }

  // System A & B presets + modular System B switches.
  $("select-preset-a").addEventListener("change", (e) => {
    state.presetA = Number(e.target.value) || 0;
    state.wasm.lab_set_preset(0, state.presetA);
    resetHistory();
    sampleAndRender(true);
  });
  $("select-preset-b").addEventListener("change", (e) => {
    state.presetB = Number(e.target.value) || 0;
    state.bCustom = false;
    state.wasm.lab_set_preset(1, state.presetB);
    syncBSwitchesFromPreset(state.presetB);
    resetHistory();
    sampleAndRender(true);
  });

  $("tog-tracking").addEventListener("change", (e) => applyBToggle(0, e.target.checked ? 1 : 0));
  $("select-mask-grid").addEventListener("change", (e) => applyBToggle(1, Number(e.target.value) || 0));
  $("tog-phase").addEventListener("change", (e) => applyBToggle(2, e.target.checked ? 1 : 0));
  $("tog-cross-zone").addEventListener("change", (e) => applyBToggle(3, e.target.checked ? 1 : 0));
  $("tog-contrast").addEventListener("change", (e) => applyBToggle(4, e.target.checked ? 1 : 0));
  $("tog-dark-stack").addEventListener("change", (e) => applyBToggle(5, e.target.checked ? 1 : 0));
  $("tog-anti-stripe").addEventListener("change", (e) => applyBToggle(6, e.target.checked ? 1 : 0));
  $("select-sensor-shift").addEventListener("change", (e) => applyBToggle(7, Number(e.target.value) || 0));

  // Shooting & battery modes.
  $("select-shooting-mode").addEventListener("change", (e) => {
    state.shootingMode = Number(e.target.value) || 0;
    state.wasm.lab_set_shooting_mode(state.shootingMode);
    updateModeSummary();
    resetHistory();
    sampleAndRender(true);
  });
  $("select-battery-mode").addEventListener("change", (e) => {
    state.batteryMode = Number(e.target.value) || 0;
    state.wasm.lab_set_battery_mode(state.batteryMode);
    updateModeSummary();
    sampleAndRender(true);
  });

  // Direct pointer gestures + image file drop on both viewfinders.
  for (const cid of ["canvas-a", "canvas-b"]) {
    const cv = $(cid);
    cv.addEventListener("pointerdown", (e) => onCanvasPointerDown(cv, e));
    cv.addEventListener("pointermove", (e) => onCanvasPointerMove(cv, e));
    cv.addEventListener("pointerup", () => {
      state.dragging = false;
    });
    cv.addEventListener("pointercancel", () => {
      state.dragging = false;
    });
    cv.addEventListener("dragover", (e) => {
      e.preventDefault();
    });
    cv.addEventListener("drop", (e) => {
      e.preventDefault();
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) handlePhotoFile(f);
    });
  }

  // Release any live webcam tracks immediately if the user navigates away.
  window.addEventListener("pagehide", () => stopWebcam(false));

  // Keyboard shortcuts (ignored when typing inside form controls).
  window.addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const tag = (e.target && e.target.tagName) || "";
    const inControl = tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA";
    if (e.key === "Escape") {
      if (dlg.open) dlg.close();
      return;
    }
    if (inControl) return;
    if (e.key === "?") {
      e.preventDefault();
      if (dlg.open) dlg.close();
      else if (dlg.showModal) dlg.showModal();
      return;
    }
    if (e.code === "Space") {
      e.preventDefault();
      $("btn-half-press").click();
    } else if (e.key === "Enter" && tag !== "BUTTON" && tag !== "A" && tag !== "SUMMARY") {
      e.preventDefault();
      captureLoupe();
    } else if (e.key === "b" || e.key === "B") {
      runHundredShotTest();
    } else if (e.key === "s" || e.key === "S") {
      $("btn-slowmo").click();
    } else if (e.key === "p" || e.key === "P") {
      $("btn-pause").click();
    } else if (e.key === "w" || e.key === "W") {
      $("btn-whip-pan").click();
    } else if (e.key === "r" || e.key === "R") {
      $("btn-reset").click();
    } else if (e.key === "d" || e.key === "D") {
      $("btn-theme").click();
    } else if (e.key >= "1" && e.key <= "8") {
      selectScene(Number(e.key) - 1);
    }
  });
}

function canvasNormCoords(canvas, e) {
  const r = canvas.getBoundingClientRect();
  return [
    clamp((e.clientX - r.left) / Math.max(1, r.width), 0.04, 0.96),
    clamp((e.clientY - r.top) / Math.max(1, r.height), 0.06, 0.94),
  ];
}

function onCanvasPointerDown(canvas, e) {
  if (!state.wasm) return;
  canvas.setPointerCapture(e.pointerId);
  const [nx, ny] = canvasNormCoords(canvas, e);
  state.dragging = true;
  state.dragStart = [nx, ny];
  const g = state.lastData ? state.lastData.g : null;
  state.panOrigin = g ? [g.panXy[0], g.panXy[1]] : [0, 0];

  const mode = e.shiftKey ? "pan" : state.tool;
  if (mode === "tap") {
    state.wasm.lab_tap_focus(nx, ny);
    sampleAndRender(true);
  } else if (mode === "move") {
    state.wasm.lab_drag_subject(nx, ny, -1);
    sampleAndRender(true);
  }
}

function onCanvasPointerMove(canvas, e) {
  if (!state.dragging || !state.wasm) return;
  const [nx, ny] = canvasNormCoords(canvas, e);
  const mode = e.shiftKey ? "pan" : state.tool;
  if (mode === "move") {
    state.wasm.lab_drag_subject(nx, ny, -1);
  } else if (mode === "pan" && state.dragStart) {
    const px = clamp(state.panOrigin[0] - (nx - state.dragStart[0]) * 0.65, -0.35, 0.35);
    const py = clamp(state.panOrigin[1] - (ny - state.dragStart[1]) * 0.55, -0.25, 0.25);
    state.wasm.lab_set_pan(px, py);
  } else if (mode === "tap") {
    state.wasm.lab_tap_focus(nx, ny);
  }
}

// =============================================================================
// Main 60 fps Animation Loop
// =============================================================================

function resetHistory() {
  state.history.length = 0;
}

function pushHistoryPoint(data) {
  const { g, a, b } = data;
  const aShift = a.shiftMode === 1 ? Math.hypot(a.shiftXUm, a.shiftYUm) : a.shiftZUm;
  const bShift = b.shiftMode === 1 ? Math.hypot(b.shiftXUm, b.shiftYUm) : b.shiftZUm;
  state.history.push({
    t: g.timeMs,
    subj: g.subjectM,
    a: a.focusM,
    b: b.focusM,
    bNear: b.dofNearM,
    bFar: Math.min(DOF_MAX_M, b.dofFarM),
    aShift,
    bShift,
  });
  if (state.history.length > state.maxHistory) {
    state.history.shift();
  }
}

function sampleAndRender(forceCurves = false) {
  const data = readTelemetry();
  state.lastData = data;
  if (forceCurves || state.frameCounter % 4 === 0) {
    refreshCurves();
  }
  renderAll(data);
  return data;
}

function renderAll(data) {
  const { g, a, b } = data;
  if (state.paneMode !== "b") {
    renderViewfinder($("canvas-a"), g, a, state.curveA, 0, true);
    renderDofScale($("dof-a"), g, a, 0);
  }
  if (state.paneMode !== "a") {
    renderViewfinder($("canvas-b"), g, b, state.curveB, 1, true);
    renderDofScale($("dof-b"), g, b, 1);
  }
  updateSystemDom("a", g, a, 0);
  updateSystemDom("b", g, b, 1);
  updateTopReadouts(g, a, b);
  renderTimeline();
  if ($("details-modes").open) {
    renderEnergyCanvas(a, b);
  }
}

function onFrame(nowMs) {
  if (!state.ready) return;
  const wallDt = state.lastRafMs > 0 ? Math.min(50, Math.max(4, nowMs - state.lastRafMs)) : 16.67;
  state.lastRafMs = nowMs;
  state.fpsEma = state.fpsEma * 0.92 + (1000 / Math.max(4, wallDt)) * 0.08;

  if (!state.paused) {
    // Stream live webcam RGB into WASM at ~15 Hz (keeps main thread locked at 60 fps).
    if (state.webcamVideo && state.webcamVideo.readyState >= 2 && nowMs - state.lastWebcamUploadMs > 66) {
      uploadCustomSourceToWasm(state.webcamVideo);
      state.lastWebcamUploadMs = nowMs;
    }

    const simDt = state.slowMo ? Math.max(4.16, wallDt * 0.25) : 16.6667;
    state.wasm.lab_step(simDt);
    state.frameCounter += 1;
    const data = readTelemetry();
    state.lastData = data;
    pushHistoryPoint(data);
    if (state.frameCounter % 4 === 0) refreshCurves();
    renderAll(data);

    if (state.frameCounter % 30 === 0) {
      $("engine-pill-text").textContent = `WASM ${Math.round(clamp(state.fpsEma, 30, 120))} fps · Local`;
    }
  }
  requestAnimationFrame(onFrame);
}

// =============================================================================
// Small Drawing & Formatting Helpers
// =============================================================================

function themePalette() {
  if (state.theme === "dark") {
    return {
      ink: "#f3f0ea",
      secondary: "#c4bfb5",
      muted: "#969084",
      border: "#32302b",
      accent: "#e4633b",
      ok: "#3cc887",
      err: "#ee6a5e",
      info: "#6db3ef",
      dofBandA: "rgba(228, 99, 59, 0.18)",
      dofBandB: "rgba(60, 200, 135, 0.20)",
    };
  }
  return {
    ink: "#171614",
    secondary: "#504c46",
    muted: "#6c675f",
    border: "#ddd8ce",
    accent: "#b83a14",
    ok: "#196844",
    err: "#9b2319",
    info: "#1d4e78",
    dofBandA: "rgba(184, 58, 20, 0.14)",
    dofBandB: "rgba(25, 104, 68, 0.16)",
  };
}

function drawCornerFrame(ctx, x, y, w, h, dashed) {
  if (dashed) {
    ctx.strokeRect(x, y, w, h);
    return;
  }
  const c = Math.max(6, Math.min(14, Math.min(w, h) * 0.24));
  ctx.beginPath();
  ctx.moveTo(x, y + c);
  ctx.lineTo(x, y);
  ctx.lineTo(x + c, y);
  ctx.moveTo(x + w - c, y);
  ctx.lineTo(x + w, y);
  ctx.lineTo(x + w, y + c);
  ctx.moveTo(x + w, y + h - c);
  ctx.lineTo(x + w, y + h);
  ctx.lineTo(x + w - c, y + h);
  ctx.moveTo(x + c, y + h);
  ctx.lineTo(x, y + h);
  ctx.lineTo(x, y + h - c);
  ctx.stroke();
}

function drawArrow(ctx, x0, y0, x1, y1, color) {
  const ang = Math.atan2(y1 - y0, x1 - x0);
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1, y1);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x1 - 7 * Math.cos(ang - 0.45), y1 - 7 * Math.sin(ang - 0.45));
  ctx.lineTo(x1 - 7 * Math.cos(ang + 0.45), y1 - 7 * Math.sin(ang + 0.45));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawHudTag(ctx, x, y, text, bg, fg, small = false) {
  ctx.save();
  ctx.font = `600 ${small ? 9.5 : 10.5}px ui-monospace, monospace`;
  const tw = ctx.measureText(text).width;
  const h = small ? 16 : 18;
  ctx.fillStyle = bg;
  roundedRectPath(ctx, x, y, tw + 10, h, 4);
  ctx.fill();
  ctx.fillStyle = fg;
  ctx.textAlign = "left";
  ctx.fillText(text, x + 5, y + h - 4.5);
  ctx.restore();
}

function drawHudTagRight(ctx, rightX, y, text, bg, fg, small = false) {
  ctx.save();
  ctx.font = `600 ${small ? 9.5 : 10.5}px ui-monospace, monospace`;
  const tw = ctx.measureText(text).width;
  drawHudTag(ctx, Math.max(6, rightX - tw - 10), y, text, bg, fg, small);
  ctx.restore();
}

function roundedRectPath(ctx, x, y, w, h, r) {
  const rr = Math.min(r, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.arcTo(x + w, y, x + w, y + h, rr);
  ctx.arcTo(x + w, y + h, x, y + h, rr);
  ctx.arcTo(x, y + h, x, y, rr);
  ctx.arcTo(x, y, x + w, y, rr);
  ctx.closePath();
}

function activeObstacleDistance(g) {
  const b = g.obstacleBits;
  if ((b & 16) !== 0 && Math.abs(g.poleX - g.subjectXy[0]) < 0.16) return g.poleM;
  if ((b & 1) !== 0) return g.fenceM;
  if ((b & 2) !== 0) return g.branchM;
  if ((b & 8) !== 0) return g.glareM;
  if ((b & 4) !== 0) return g.glassesM;
  return null;
}

function presetLabel(idx, isCustom) {
  const base = PRESET_NAMES[idx] || "Custom";
  return isCustom ? `${base} (custom)` : base;
}

function fmtDist(m) {
  if (!Number.isFinite(m) || m >= 99) return "∞";
  if (m < 0.95) return `${Math.round(m * 100)} cm`;
  if (m < 10) return `${m.toFixed(2)} m`;
  return `${m.toFixed(1)} m`;
}

function fmtThickness(m) {
  if (!Number.isFinite(m) || m >= 99) return "∞";
  if (m < 0.02) return `${(m * 1000).toFixed(0)} mm`;
  if (m < 1.0) return `${(m * 100).toFixed(m < 0.15 ? 1 : 0)} cm`;
  if (m < 10) return `${m.toFixed(2)} m`;
  return `${m.toFixed(1)} m`;
}

function fmtFocal(mm) {
  return Number.isInteger(mm) ? `${mm} mm` : `${mm.toFixed(1)} mm`;
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

// =============================================================================
// Boot
// =============================================================================

async function boot() {
  const pill = $("engine-pill");
  const pillTxt = $("engine-pill-text");
  try {
    initOffscreenBuffers();
    await instantiateLabWasm();
    await tryLoadNeuralWeights();
    loadCatalog();
    syncBSwitchesFromPreset(state.presetB);
    updateModeSummary();
    wireControls();
    setupResizeObserver();

    state.ready = true;
    pill.dataset.ready = "true";
    pillTxt.textContent = "WASM 60 fps · Local";
    const initial = sampleAndRender(true);
    pushHistoryPoint(initial);
    requestAnimationFrame(onFrame);
  } catch (err) {
    pill.dataset.error = "true";
    pillTxt.textContent = "Engine failed to load";
    $("why-a").textContent = `Could not start Autofocus Lab: ${err && err.message ? err.message : err}`;
    $("why-b").textContent = "Run ./web/build.sh and open over a local HTTP server.";
  }
}

boot();
