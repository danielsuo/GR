# Ricoh GR Target Family (`ricoh-gr-iii`, `ricoh-gr-iiix`, `ricoh-gr-iv`): `A7RTOS` Emulator & Code-Cave Reference

> **Target-family scope:** Every virtual address, partition offset, `A7RTOS` prototype, SHA-256
> hook-site digest, and measured latency below applies **strictly to the Ricoh GR target family**
> (`ricoh-gr-iii` / `gr3` / `KB588` v2.21, `ricoh-gr-iiix` / `gr3x` / `KB609` v1.71, and `ricoh-gr-iv` /
> `gr4` / `KB636` v1.21 on the Socionext Milbeaut SC2000A platform). All other registered vendors
> (Panasonic Lumix `fw/src/targets/panasonic-lumix/mod.rs`, Fujifilm X `fw/src/targets/fujifilm-x/mod.rs`)
> and the camera-agnostic `#![no_std]` layers (`af/*`, `fw/src/catalog.rs`,
> `fw/hooks/src/contract.rs`) are strictly isolated from these symbols. See [`../SPEC.md`](../SPEC.md)
> and [`adding_a_camera.md`](adding_a_camera.md) for the multi-camera architecture.

Clean-room specification for the Ricoh GR target fixtures (`gr_sim_cpu_rtos::targets::ricoh_gr`)
running on the vendor-agnostic ARM32 RTOS execution harness (`sim/cpu/rtos`, `gr-sim-cpu-rtos` /
`gr-rtos-emu` CLI) and the Ricoh GR hook targets inside `fw/hooks`
(`gr-fw-hooks::targets::{ricoh_gr3, ricoh_gr4}`). Contains symbolic virtual addresses, clean-room
C++ prototypes, struct offsets, and measured emulation telemetry only — **zero proprietary firmware
bytes**.

## 1. Ricoh GR Target Isolation & Module Layout

- `fw/src/targets/ricoh-gr/` (`mod.rs` and submodules in `gr-fw`) — Ricoh Type-2 LZSS
  unpacker/verifier, 16-byte tagged partition parser, 8-partition write-safety fence, stock backup,
  reversible Stage A SD trial pack, and `A7RTOS` AF/lens table extractor.
- `fw/hooks/src/contract.rs` (`gr-fw-hooks`) — Camera-agnostic `#![no_std]` AF hook, cave-region,
  actuator-fence, and shared-RAM mailbox/seqlock/CRC-32 telemetry ring contract (zero Ricoh VAs or
  symbols).
- `fw/hooks/src/targets/{ricoh_gr3,ricoh_gr4}.rs` (`gr-fw-hooks`, with `targets::ricoh_gr4` also
  re-exported as `gr_fw_hooks::gr4_v121`) — GPL-clean `#![no_std]` Ricoh GR III/IIIx/IV hook
  descriptors and `std`-gated freestanding C++17 (`clang++ -target armv7a-none-eabi -mcpu=cortex-a7`
  + `ld.lld --gc-sections --fatal-warnings --orphan-handling=error` + `llvm-objcopy`) cave
  builders, symbolic linker scripts (`ld/gr3_v221_syms.ld`, `ld/gr4_v121_syms.ld`,
  `ld/gr4_v121_ro_caves.ld`), and C++17 caves (`cpp/sw_focus_limiter.cpp`,
  `cpp/zaf_conf_neon_mlp.cpp`, `cpp/gr4_v121_hooks.cpp`).
- `fw/hil/ricoh-gr-iv/` (`gr-fw-hil-ricoh-gr4`) — Zero-flash Ricoh GR IV `v1.21` stock-tether bridge
  and volatile Core 3 Linux `af-camd` / Stage B shared-RAM mailbox target.
- `sim/cpu/core3/` (`gr-core3-qemu`, binaries `gr-core3-parity`, `gr-core3-vision`) —
  Vendor-agnostic, firmware-free ARMv7-A Linux (Cortex-A7 + NEON/VFPv4) QEMU parity and HTTP
  `Range`/`206` harness (package name and path preserved from the Ricoh GR Core 3 companion CPU).
- `sim/cpu/rtos/` (`gr-sim-cpu-rtos`, binary `gr-rtos-emu`) — Vendor-agnostic Unicorn `=2.1.5`
  (`default-features = false, features = ["arch_arm"]`, installed via Cargo — zero `vendor/` tree
  or checked-in binaries) ARM32 Cortex-A7 + VFPv4/NEON harness, non-destructive in-RAM
  `PatchOverlay`, and pluggable `RtosAfStep` closed-loop simulation trait, paired with the
  Ricoh GR target fixtures (`targets::ricoh_gr`: SHA-256-gated `A7RTOS` loader, stock AF/lens
  wrappers, GR IV trace decoder, and JSON differential/RGB-D runners).
- `docs/harnessed_functions.md` — Verified Ricoh GR III/IIIx/IV VAs, prototypes, struct layouts,
  and measured instruction/latency budgets.

## 2. Memory Map, Coprocessor Setup, and Fail-Closed Safety Fence

| Image | Unpacked File | File Offset | `A7RTOS` Size | Load Base | `.text` (`R\|X`) | `.rodata` (`R`) | `.data`/`.bss` (`R\|W`) | `A7RTOS` SHA-256 |
|---|---|---:|---:|---:|---|---|---|---|
| GR III `v2.21` | `gr3_full.bin` | `0x10870` | `17,557,824 B` (`0x10be940`) | `0x53000000` | `0x53000000..0x538f5000` | `0x538f5000..0x540be940` | `0x55000000..0x55803ef4` (LMA `0x54084640`, `.data` `0x3a300`) | `9117ae44764d6c542c2b8d1b138a6132261125873c7d77f571277767279463b7` |
| GR IIIx `v1.71` | `gr3x_full.bin` | `0x10870` | `17,557,824 B` (`0x10be940`) | `0x53000000` | `0x53000000..0x538f5000` | `0x538f5000..0x540be940` | `0x55000000..0x55803ef4` (LMA `0x54084640`, `.data` `0x3a300`) | `2ba5e74c6b1564c5787c068d46bdf90b7571b497d2d543309e7a930b98e5b75c` |
| GR IV `v1.21` | `gr4_full.bin` | `0x17d28` | `21,024,256 B` (`0x140ce00`) | `0x53000000` | `0x53000000..0x53b75000` | `0x53b75000..0x5440ce00` | `0x55000000..0x55839014` (LMA `0x543b4900`, `.data` `0x58500`) | `23b992203f1afe23b7deebcec97a076a58714be5ea13143f74ff96c20851ef11` |

- **GR III `v2.21` vs GR IIIx `v1.71` parity:** Only `26` bytes differ across all `17,557,824` bytes (all build-timestamp/version metadata outside AF); unified AF `.text` `[0x533e0000, 0x536b0000)` is 100% byte-identical (`sha256 = 723fd5ead035dba135e7c9b0e0030ac0ee036273a00d5dfcb1af9ed203a2835f`).
- **Cortex-A7 VFPv4/NEON init:** Grants `NSACR.{CP11,CP10} = 0x0c00` (`p15, 0, c1, c1, 2`, clearing `NSASEDIS`/`NSD32DIS`), sets `CPACR = 0x00f00000` (`p15, 0, c1, c0, 2`, clearing `ASEDIS`/`D32DIS`), runs `ISB`, sets `FPEXC.EN = 0x40000000`, executes a live 128-bit NEON probe, and verifies both registers.
- **Isolated arenas:** Call stack `0x5f000000..0x5f010000` (`CALLER_SP_VA = 0x5f00f000`, 256-byte position-salted canary redzones above caller `sp` and at stack floor), scratch `0x5f100000..0x5f13f000`, hook control/telemetry RAM `0x5f13f000..0x5f140000`, bump heap `0x5f200000..0x5f240000`, return trampoline `0x5fff0000`.
- **Fail-closed safety guards:** Every call enforces pre-seeded non-trivial AAPCS callee-saved sentinels (`r4–r11`, `d8–d15`, `sp`, `cpsr` mode/mask/endian/IT invariants), stack redzones, `W^X` segment permissions, explicit non-stack write allowlists, hard `max_instructions` watchdog, and unmapped-MMIO traps. `PatchOverlay` operates purely in RAM (never modifying disk or emitting flashable files), blocks `BOOTPARA`/`DRAMPARA`/`PARTPARA`/`M0`/`BOOT`/`CPU`/`SRIC`/`FDRVPARA`, `A7RTOS` boot vectors/header (`0x53000000..0x53002200`), and the L1 MMU translation table (`0x53004000..0x53008000`), verifies the exact 4-byte stock hook SHA-256 and `BL`/`BLX` reach/alignment, and checks uniform `0x00`/`0xFF` cave fill and non-overlap.

## 3. Harnessed Stock `A7RTOS` AF, Lens, and Model-ID Functions

| Function (Clean-Room Name) | GR III `v2.21` / IIIx `v1.71` VA | GR IV `v1.21` VA | Clean-Room Prototype & Key Struct Offsets |
|---|---|---|---|
| `ZafContrastBase::CalcFirstDiff` | `0x533eaa54` | `0x5360b584` | GR3/3x: `uint32_t(void* self, const uint16_t* w, uint32_t pairs, uint32_t lag)` (`sum_{i=0}^{pairs-1} \|w[i] - w[i + lag]\|` within `w[0..pairs+lag)`); GR4: `uint32_t(void* self, const uint16_t* w, uint32_t count)` (`count - 1` adjacent pairs, `lag = 1`) — 8-wide NEON `vabd.u16` + `vpadal.u16`. Zero writes. |
| `ZafCorrelationBase::CalcSadAndSsd` | `0x533eac00` | `0x5360b750` | `void(void* self, const uint16_t* left, const uint16_t* right, uint32_t count, uint32_t* out_sad, uint32_t* out_ssd)` — single-pass 8-wide NEON L1 SAD (`sum \|L-R\|`) + L2 SSD (`sum (L-R)^2`) + scalar tail; GR4 adds `count == 0` guard. |
| `ZafContrast::CalcShiftedLrContrast` | `0x5341bba4` | — | `void(void* self, const uint16_t* left, const uint16_t* right, uint32_t count, int16_t shift, uint32_t out[3])` — calls `0x533eaa54` on overlap window for `shift >= 0` or `shift < 0`; writes `out = {L, R, (L+R)>>1}`. |
| `ZafContrast::EvaluateContrastGate` | — | `0x53634228` | `bool(ZafContrast* self, const uint16_t* left, const uint16_t* right, uint32_t count)` — scales `.rodata` threshold (`480 * count / 69` via `__aeabi_uidiv` `0x53154aa4`, 20% below GR3's `600`), calls `0x5360b584` on L/R; `self`: `+0x04 mode_idx:u8`, `+0x08 thr:u16`, `+0x0c left:u32`, `+0x10 right:u32`, `+0x14 l_ok:u8`, `+0x15 r_ok:u8`, `+0x16 gate:u8`. |
| `ZafCorrelation::SelectBetterCandidate` | `0x5341d7b8` | `0x53634c3c` | `void(ZafCorr* self, const uint32_t* a, const uint32_t* b, const uint32_t* c, const uint32_t* d)` — promotes candidate iff `!has_best` or `cand_sad * best_contrast < best_sad * cand_contrast` (`c[+0x08] = contrast`; `d[+0x10]` GR3 / `d[+0x08]` GR4 `= sad`; `self` `has_best/tag/contrast/sad`: `+0x1d/+0x1a8/+0x1d0/+0x1e4` GR3, `+0x13/+0x11c/+0x144/+0x150` GR4). |
| `ZafCorrelation::ScaleContrastThreshold` | `0x5341ccc4` | — | `void(ZafCorr* self)` — reads `.rodata` `0x53c1fe98[op_acc[+0x214]]` (`self[+0x0c]`), scales by `0.6x/1x/1x/2x/3x` for `af_mode = 0..4` (`self[+0x10][+0x29]`), stores `u16` at `self[+0x1ee]`. |
| `ZafDefocus::PhaseToDefocusUm` | — | `0x53636690` | `int32_t(const ZafDefocus* self, int32_t phase_px)` — VFPv4 `f32`/`f64` cubic `round_half_away(c0*x + c1*x^2 + c2*x^3)` for `x = phase_px * info[+0x78]` from `.rodata` `0x53ee2258` indexed by `(self[+0x08], info[+0x55])`, clamped to `[-65535, +65535]`. Zero writes. |
| `CafDetection::RefinePeakIndex` | `0x5340e4ac` | — | `uint32_t(const CafDet* self)` — VFPv4 `vcmpe.f32` comparing `curve[idx - 1] > curve[idx]` (`self[+0x04] = float* curve`, `self[+0x10] = uint32_t idx`), returning `0` if `idx == 0`, `idx - 1` if strictly greater, else `idx`. Zero writes. |
| `CafProjectDependData::{GetDetectParam,GetScanParam}` | `0x5341b5d8`, `0x5341b69c` | — | `uint32_t(void)` — reads initialized `.data` `0x550130d8..0x55013108` indexed by `(focus_mode 0..2, GetProjectType())` via unstubbed `0x533f248c -> 0x535653b0 -> 0x536b7ac4`: `KB588` GR III `detect=[100,75,100], scan=[120,85,120]`; `KB609` GR IIIx `detect=[200,90,400], scan=[240,110,500]`. |
| `CafProcess::UpdateFocusLimitState` + `AfOtherAccess::GetFocusLimitMode` | `0x533f4a50` -> `0x533f136c` | — | `void(CafProcess* self)` — queries `SwFocusLimiter` mode (`0..3`); `mode=1` sets `self[+0x14ea5]=1` (Macro limit), `mode=2/3` with `self[+0xc474]==1 && self[+0xc484]==2` invokes `vtable[+0x1c](self, self[+0xc45e] ? 2 : 1)` and sets `self[+0xc47b]=1`. |
| `SystemConfig::{SetupProjectType,GetProjectType}` + `CommonPropertyManager::{GetFocalLengthMmWithOutAdapter,IsGr3xFocalLength}` + `FocusControl::GetHp*` | `0x536b7718`, `0x536b7ac4`, `0x535564f4`, `0x53556570`, `0x53700660`, `0x537007a0`, `0x537007e8`, `0x53700820` | — | Full runtime model-ID dispatch writing `[0x55018d38]`: `ProjectId=588` (`KB588` GR III) -> `enum=1`, `s0=18.3f` mm, `is_gr3x=false`, HP `1500/500 pps`, backoff `87` pulses, table `0x53f07ba4`; `ProjectId=609` (`KB609` GR IIIx) -> `enum=0`, `s0=26.1f` mm, `is_gr3x=true`, HP `2000/1000 pps`, backoff `66` pulses, table `0x53f07400`. |

## 4. Freestanding C++17 + ARMv7 NEON Code-Cave Proofs

Verified free zero-filled executable cave window: `0x53002200..0x53004000` (`7,680 B`) in both GR III `v2.21` / GR IIIx `v1.71` and GR IV `v1.21`.

| Cave Suite | Target | Hook VA (`BL`) | Cave VA / Size | Disabled Overhead | Active Max Overhead | 1-IPC Latency (Budget) | Differential Outcome |
|---|---|---|---|---:|---:|---|---|
| `cpp/sw_focus_limiter.cpp` | GR III `v2.21` / IIIx `v1.71` | `0x533f4a6c` | `0x53002200` / `376 B` (cap `1,024 B`) | `+11` insns | `+102` diff / `+117` holdout | `0.170–0.195 us` @ 600 MHz (`<= 120` insns) | Exact stock match when disabled; unlocks `MacroWindow`/`NearPriority`/`FarInfinity`, clamps target pulse with 64-bit overflow-safe directional backlash pre-comp (capped at `24`), never crosses `[0, 1022]` factory optical endstops (verified in both ARM and Thumb-2 cave ISA modes). |
| `cpp/zaf_conf_neon_mlp.cpp` | GR III `v2.21` / IIIx `v1.71` | `0x5341bc0c` | `0x53002600` / `3,216 B` (cap `4,096 B`) | `+37` insns | `+1,087` mean / `+1,218` max | `1.811 / 2.030 us` @ 600 MHz (`<= 1,800` insns, `<< 10 us`) | 100% bit-identical to unpatched stock across all `1,674` holdout zones per body when disabled; 8-wide NEON lagged-pair feature extractor + self-trained `145 B` INT8 `8 -> 16 -> 1` ReLU `PhaseConf-MLP` cuts `locked_holdout` ZAF false-accept rate `86.2% -> 6.5%` (GR III) and `84.0% -> 9.4%` (GR IIIx). |
| `cpp/zaf_conf_neon_mlp.cpp` | GR IV `v1.21` | `0x53634290` | `0x53002600` / `3,136 B` (cap `4,096 B`) | `+22` insns | `+1,024` mean / `+1,138` max | `1.280 / 1.423 us` @ 800 MHz (`<= 1,800` insns, `<< 10 us`) | Same cave C++17 source cross-linked against `ld/gr4_v121_syms.ld`; 100% bit-identical across all `2,970` holdout zones when disabled; cuts `locked_holdout` ZAF false-accept rate `86.8% -> 11.3%` and closed-loop false-lock rate `36.0% -> 21.3%` with 0 AAPCS/VFP/CPSR/redzone violations. |

## 5. Self-Trained INT8 `PhaseConf-MLP` & Frozen 75-Scene `locked_holdout` Benchmark

- **Weights artifact:** `fw/hooks/weights/phase_conf_mlp_v1.json` (and byte-identical auto-generated `fw/hooks/cpp/phase_conf_mlp_weights.hpp`), `145` signed INT8 bytes (`8 -> 16 -> 1` ReLU), raw parameter SHA-256 `4c67f8beff5b231dc799aa428a6bb3d2e509eb35718894afdb384bf99e70f96a`, license `MIT OR Apache-2.0`.
- **Strict 3-way split provenance:** Trained deterministically via `scripts/train_phase_conf_mlp.py --seed 20261224 --epochs 36` (pure Python 3 stdlib STE QAT) on `11,502` stock-Unicorn ZAF subwindows from the `45`-scene `train` split (`data/manifest.json`) plus `820` seed-only 1D parametric step/noise/comb/occlusion priors, with checkpoint and per-body `min_confidence_q8` (`140` GR III, `128` GR IIIx, `126` GR IV; `val` AUROC `0.8287 / 0.8735 / 0.8247`) selected strictly on the `30`-scene `val` split (`2,592` records; `holdout_scenes_used = 0`), then evaluated once on the untouched `75`-scene `locked_holdout` x `6` EVs (`+12, +6, +2, 0, -2, -4`) at `f/2.8` (`optical_black` calibrated DNG read/shot noise; `450` trials/body). In this firmware-in-the-loop harness, every ZAF contrast/SAD/candidate/defocus kernel, CAF peak refinement, limiter state update, and KB588/KB609 project dispatch executes literally in ARM32 Unicorn, while the outer AF state machine and `ZafConfConfig`'s per-zone sideband (`noise_floor_per_px`, `second_best_ratio_q7`, `left_contrast_hint`) are supplied by `sim/cpu/rtos/src/rgbd_bench.rs` (and limiter moves consume `tel.clamped_pulse` with single-leg backlash handled uniformly by the closed-loop stepper helper):

| Body | Arm | ZAF FAR | Edge Recall (EV+12) | `<=0.5c` | `<=1.0c` | `<=1.0s` | MTF50 | FalseLock | P50 / P95 ms | Cave B | Dynamic Overhead |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| GR III `v2.21` (`KB588`) | `stock-unicorn` | `86.2%` | `74.4%` (`38.5%`) | `19.1%` | `32.2%` | `57.6%` | `0.449` | `29.8%` | `676.3 / 1288.0` | `0` | baseline (`0` violations) |
| GR III `v2.21` (`KB588`) | `patched-unicorn` | `6.5%` | `38.3%` (`36.3%`) | `22.7%` | `38.0%` | `62.9%` | `0.487` | `24.0%` | `758.7 / 1321.0` | `3,216` | `+1,087` mean / `+1,218` max (`1.811 / 2.030 us`) |
| GR IIIx `v1.71` (`KB609`) | `stock-unicorn` | `84.0%` | `75.6%` (`37.7%`) | `15.6%` | `25.8%` | `43.1%` | `0.380` | `37.3%` | `728.0 / 1282.6` | `0` | baseline (`0` violations) |
| GR IIIx `v1.71` (`KB609`) | `patched-unicorn` | `9.4%` | `40.2%` (`37.7%`) | `18.0%` | `30.4%` | `47.8%` | `0.410` | `29.8%` | `812.6 / 1297.8` | `3,216` | `+1,086` mean / `+1,204` max (`1.810 / 2.007 us`) |
| GR IV `v1.21` (`KB636`) | `stock-unicorn` | `86.8%` | `78.3%` (`46.7%`) | `22.2%` | `37.8%` | `56.2%` | `0.472` | `36.0%` | `536.9 / 1309.9` | `0` | baseline (`0` violations) |
| GR IV `v1.21` (`KB636`) | `patched-unicorn` | `11.3%` | `46.4%` (`44.6%`) | `25.8%` | `43.3%` | `64.7%` | `0.525` | `21.3%` | `606.1 / 1311.7` | `3,136` | `+1,024` mean / `+1,138` max (`1.280 / 1.423 us`) |

- **In-PDAF coverage gains & `SwFocusLimiter` (`376 B`, `+117` max insns = `0.195 us` @ 600 MHz) on `locked_holdout`:** Within PDAF-covered holdout scenes, `<=1.0c` rises `25.8% -> 39.8%` on GR III (`31` `pdaf_center_imx293` scenes), `23.1% -> 34.4%` on GR IIIx (`31` scenes), and `37.6% -> 45.2%` across all `55` GR IV IMX571 PDAF scenes (`39.2% -> 48.4%` on `pdaf_center_imx293`, `35.4% -> 41.0%` on `pdaf_mid_imx571_only`). On `FarFrom1m` (`>= 1.0 m`, `59/75` scenes), GR III in-window P50 drops `652 -> 567 ms` vs stock (`735 -> 567 ms` vs MLP-only; CDAF sweep P50 `831 -> 616 ms` vs unbounded MLP-only, `<=1.0c` `35.9% -> 42.9%`, FalseLock `25.4% -> 21.5%`) and GR IIIx in-window P50 drops `691 -> 680 ms` vs stock (`766 -> 680 ms` vs MLP-only; CDAF sweep P50 `927 -> 848 ms` vs unbounded MLP-only, `<=1.0c` `29.9% -> 35.3%`, FalseLock `34.7% -> 28.2%`). On `NearTo0p8m` (`<= 0.8 m`, `15/75` scenes, bounding the sweep ceiling to the near window `353`/`359` pulses like macro mode), GR III `<=1.0c` improves `16.7% -> 31.1%` (FalseLock `46.7% -> 27.8%`, P50 `714 / 939 / 764 ms` across `stock / mlp / mlp+lim`) and GR IIIx `<=1.0c` improves `7.8% -> 18.9%` (FalseLock `50.0% -> 41.1%`, P50 `801 / 1138 / 889 ms` across `stock / mlp / mlp+lim`), with `0` motor or endstop violations. All `1,350` holdout trials (`6,318` PDAF zones) pass disabled-cave pass-through bit-identity and leave on-disk firmware files untouched.

## 6. Host Dependencies, CLI, & Verification Commands

Zero dependencies, vendor trees, or binary blobs are checked in. Install via system packages / rustup / Cargo:
- Rust stable (`cargo`, `rustc`) — fetches pinned `unicorn-engine = "=2.1.5"` (`default-features = false, features = ["arch_arm"]`) on build
- `cmake >= 3.16` and a host C compiler + `pkg-config` (builds ARM-only `libunicorn.a`)
- LLVM cross tools for `armv7a-none-eabi` caves: `clang++` (18+), `llvm-objcopy`, `llvm-nm`, and `ld.lld` (or rustup's bundled `rust-lld`)

```bash
# Hermetic mode (no firmware blobs needed):
CARGO_BUILD_JOBS=4 env -u GR_FW_DIR cargo test --workspace
CARGO_BUILD_JOBS=4 env -u GR_FW_DIR cargo run -p gr-sim-cpu-rtos --bin gr-rtos-emu -- selftest

# Real-firmware mode (read-only GR III v2.21, GR IIIx v1.71, GR IV v1.21):
CARGO_BUILD_JOBS=4 GR_FW_DIR=/path/to/unpacked cargo test --workspace
CARGO_BUILD_JOBS=4 cargo run -p gr-sim-cpu-rtos --bin gr-rtos-emu -- selftest --fw-dir /path/to/unpacked
CARGO_BUILD_JOBS=4 cargo run -p gr-sim-cpu-rtos --bin gr-rtos-emu -- diff --fw-dir /path/to/unpacked

# Reproduce self-trained INT8 PhaseConf-MLP (train/val only) & 2D RGB-D Unicorn benchmark:
CARGO_BUILD_JOBS=4 cargo run --release -p gr-sim-cpu-rtos --bin gr-rtos-emu -- \
  export-zaf-train --fw-dir /path/to/unpacked --out /tmp/zaf_train_val.json
python3 scripts/train_phase_conf_mlp.py --dataset /tmp/zaf_train_val.json
python3 scripts/train_phase_conf_mlp.py --check
CARGO_BUILD_JOBS=4 cargo run --release -p gr-sim-cpu-rtos --bin gr-rtos-emu -- \
  bench-rgbd --fw-dir /path/to/unpacked --split holdout --out /tmp/unicorn_holdout.json
```
