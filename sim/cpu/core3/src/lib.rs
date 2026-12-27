//! Vendor-agnostic, device-free ARMv7-A Linux (Cortex-A7 + NEON/VFPv4) execution
//! and parity harness.
//!
//! Although the crate name (`gr-core3-qemu`) and workspace path (`sim/cpu/core3`)
//! are preserved for stability from the Ricoh GR Core 3 Linux companion CPU, this
//! crate has zero dependency on `fw/*` or any vendor firmware image and applies to
//! any ARMv7-A Linux target running the portable `gr-af-vision` kernels.
//!
//! - [`q7x8`]: re-exported from `gr-af-vision` (`PersonHead-Nano` `q7x8` INT8 kernels).
//! - [`range`]: HTTP `Range` / `206 Partial Content` / `416 Range Not Satisfiable` byte-slice
//!   framing built on `http` and `http-range-header` (no raw socket or hand-rolled HTTP parser).
//! - [`parity`]: deterministic cross-architecture parity report comparing native `x86_64`
//!   scalar reference output against `qemu-arm -cpu cortex-a7` NEON output via SHA-256.

pub use gr_af_vision::q7x8;
pub mod parity;
pub mod range;
