//! Non-destructive in-RAM ARM32 RTOS patch overlay with fail-closed
//! address-fence, cave-emptiness (`0x00`/`0xFF`), non-overlap, stock 4-byte
//! SHA-256, and ARM (±32 MiB) / Thumb-2 (±16 MiB) `BL` & `BLX`
//! range/interworking checks (currently parameterized with Ricoh GR `A7RTOS`
//! layout and partition fences).
//!
//! No method in this module ever touches disk or emits a flashable firmware.

use gr_fw_hooks::{CaveIsa, CompiledCave};
use serde::{Deserialize, Serialize};

use crate::error::PatchError;
use crate::firmware::{sha256_hex, A7RtosImage, A7RtosLayout, AddrRange};

const ARM_BL_MIN_DELTA: i64 = -33_554_432; // -(1 << 25)
const ARM_BL_MAX_DELTA: i64 = 33_554_428; // (1 << 25) - 4
const ARM_BLX_MAX_DELTA: i64 = 33_554_430; // (1 << 25) - 2
const THUMB2_BL_MIN_DELTA: i64 = -16_777_216; // -(1 << 24)
const THUMB2_BL_MAX_DELTA: i64 = 16_777_214; // (1 << 24) - 2
const THUMB2_BLX_MAX_DELTA: i64 = 16_777_212; // (1 << 24) - 4

#[derive(Debug, Clone)]
struct CaveInsertion {
    label: String,
    va: u32,
    bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
struct BlHook {
    label: String,
    hook_va: u32,
    from_isa: CaveIsa,
    /// Target entry address (bit 0 = 1 selects Thumb target; bit 0 = 0 selects ARM target).
    target_entry_va: u32,
    expected_stock_sha256: String,
}

/// Discriminant of an applied in-RAM patch operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PatchRecordKind {
    Cave,
    BlHook,
}

/// Audit record for one applied in-RAM cave or 4-byte `BL`/`BLX` trampoline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppliedPatchRecord {
    pub kind: PatchRecordKind,
    pub label: String,
    pub va: u32,
    pub byte_len: usize,
    pub payload_sha256: String,
}

/// Ephemeral in-RAM patched `A7RTOS` image and its verification receipt.
#[derive(Debug, Clone)]
pub struct AppliedOverlay {
    pub image: A7RtosImage,
    pub base_sha256: String,
    pub patched_sha256: String,
    pub records: Vec<AppliedPatchRecord>,
}

/// Declarative collection of code-cave payloads and 4-byte `BL`/`BLX` hooks to
/// apply exclusively in memory over a verified [`A7RtosImage`].
#[derive(Debug, Clone, Default)]
pub struct PatchOverlay {
    caves: Vec<CaveInsertion>,
    hooks: Vec<BlHook>,
    ro_ext_targets: Vec<AddrRange>,
}

impl PatchOverlay {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.caves.is_empty() && self.hooks.is_empty()
    }

    /// Permits 4-byte `BL`/`BLX` hooks to target a post-image `AP=6` RO+X
    /// extension window (e.g. `0x5441_0000..0x5444_0000`) mapped separately via
    /// `RtosHarness::map_rx_region`. Forbidden zones remain strictly blocked.
    pub fn allow_ro_ext_target(&mut self, range: AddrRange) -> &mut Self {
        self.ro_ext_targets.push(range);
        self
    }

    /// Registers a compiled freestanding C++ [`CompiledCave`] payload.
    pub fn add_compiled_cave(&mut self, cave: &CompiledCave) -> &mut Self {
        self.add_cave_bytes(&cave.entry_symbol, cave.cave_va, cave.bytes.clone())
    }

    /// Registers raw executable cave bytes to place at `va` inside a verified
    /// free `A7RTOS` code-cave window.
    pub fn add_cave_bytes(
        &mut self,
        label: impl Into<String>,
        va: u32,
        bytes: Vec<u8>,
    ) -> &mut Self {
        self.caves.push(CaveInsertion {
            label: label.into(),
            va,
            bytes,
        });
        self
    }

    /// Registers a checked 4-byte ARM or Thumb-2 `BL`/`BLX` hook at `hook_va`.
    ///
    /// - `from_isa` specifies the caller instruction set at `hook_va`.
    /// - `target_entry_va` uses ARM architectural interworking convention: bit 0
    ///   clear targets ARM (4-byte aligned), bit 0 set targets Thumb (2-byte
    ///   aligned), automatically selecting `BL` (same ISA) vs `BLX` (cross-ISA).
    /// - `expected_stock_sha256` must match the lowercase 64-char SHA-256 of the
    ///   4 unmodified stock bytes at `hook_va..hook_va+4`.
    pub fn add_bl_hook(
        &mut self,
        label: impl Into<String>,
        hook_va: u32,
        from_isa: CaveIsa,
        target_entry_va: u32,
        expected_stock_sha256: impl Into<String>,
    ) -> &mut Self {
        self.hooks.push(BlHook {
            label: label.into(),
            hook_va,
            from_isa,
            target_entry_va,
            expected_stock_sha256: expected_stock_sha256.into(),
        });
        self
    }

    /// Validates all safety invariants against `stock` before splicing a fresh
    /// in-RAM copy. `stock` is never mutated and nothing is written to disk.
    pub fn apply(&self, stock: &A7RtosImage) -> Result<AppliedOverlay, PatchError> {
        let layout = &stock.layout;
        let base = stock.bytes();
        let mut occupied: Vec<AddrRange> = Vec::with_capacity(self.caves.len() + self.hooks.len());
        let mut staged: Vec<(PatchRecordKind, String, u32, Vec<u8>)> =
            Vec::with_capacity(self.caves.len() + self.hooks.len());

        // 1. Validate all code-cave placements first.
        for cave in &self.caves {
            if cave.va % 4 != 0 {
                return Err(PatchError::MisalignedAddress {
                    what: "cave_va",
                    addr: cave.va,
                    required_align: 4,
                });
            }
            if cave.bytes.is_empty() {
                return Err(PatchError::EmptyPayload { addr: cave.va });
            }
            let len_u32 =
                u32::try_from(cave.bytes.len()).map_err(|_| PatchError::OutsideAllowedRegion {
                    addr: cave.va,
                    end: u32::MAX,
                })?;
            let range = AddrRange::from_start_len(cave.va, len_u32).ok_or(
                PatchError::OutsideAllowedRegion {
                    addr: cave.va,
                    end: u32::MAX,
                },
            )?;
            validate_allowed_text(layout, range)?;
            if !layout.cave_windows.iter().any(|w| w.contains_range(range)) {
                return Err(PatchError::OutsideCaveWindow {
                    addr: range.start,
                    end: range.end,
                });
            }
            check_no_overlap(&occupied, range)?;

            // Verify every single stock byte is uniform 0x00 or uniform 0xFF.
            let stock_slice = stock.slice_va(range.start, cave.bytes.len()).ok_or(
                PatchError::OutsideAllowedRegion {
                    addr: range.start,
                    end: range.end,
                },
            )?;
            let first = stock_slice[0];
            if first != 0x00 && first != 0xFF {
                return Err(PatchError::CaveNotEmpty {
                    addr: range.start,
                    bad_addr: range.start,
                    expected: 0x00,
                    found: first,
                });
            }
            for (i, &b) in stock_slice.iter().enumerate() {
                if b != first {
                    return Err(PatchError::CaveNotEmpty {
                        addr: range.start,
                        bad_addr: range.start + i as u32,
                        expected: first,
                        found: b,
                    });
                }
            }

            occupied.push(range);
            staged.push((
                PatchRecordKind::Cave,
                cave.label.clone(),
                cave.va,
                cave.bytes.clone(),
            ));
        }

        // 2. Validate all 4-byte BL/BLX trampolines.
        for hook in &self.hooks {
            let align = match hook.from_isa {
                CaveIsa::Arm => 4,
                CaveIsa::Thumb2 => 2,
            };
            if hook.hook_va % align != 0 {
                return Err(PatchError::MisalignedAddress {
                    what: "hook_va",
                    addr: hook.hook_va,
                    required_align: align,
                });
            }
            let hook_range = AddrRange::from_start_len(hook.hook_va, 4).ok_or(
                PatchError::OutsideAllowedRegion {
                    addr: hook.hook_va,
                    end: u32::MAX,
                },
            )?;
            validate_allowed_text(layout, hook_range)?;

            // Also ensure branch target itself lands inside allowed A7RTOS `.text`
            // or an explicitly registered post-image `AP=6` RO+X extension window
            // (still rejecting any overlap with `layout.forbidden_zones`).
            let target_addr = hook.target_entry_va & !1;
            let target_range = AddrRange::from_start_len(target_addr, 2).ok_or(
                PatchError::OutsideAllowedRegion {
                    addr: target_addr,
                    end: u32::MAX,
                },
            )?;
            let in_ro_ext = self
                .ro_ext_targets
                .iter()
                .any(|w| w.contains_range(target_range));
            if in_ro_ext {
                for &(zone, zr) in &layout.forbidden_zones {
                    if zr.overlaps(target_range) {
                        return Err(PatchError::ForbiddenZone {
                            zone,
                            addr: target_range.start,
                            end: target_range.end,
                        });
                    }
                }
            } else {
                validate_allowed_text(layout, target_range)?;
            }
            check_no_overlap(&occupied, hook_range)?;

            let expected = normalize_sha256_hex(&hook.expected_stock_sha256)?;
            let orig = stock
                .slice_va(hook.hook_va, 4)
                .ok_or(PatchError::OutsideAllowedRegion {
                    addr: hook_range.start,
                    end: hook_range.end,
                })?;
            let actual = sha256_hex(orig);
            if actual != expected {
                return Err(PatchError::StockDigestMismatch {
                    addr: hook.hook_va,
                    expected,
                    actual,
                });
            }

            let encoded = encode_branch_link(hook.hook_va, hook.from_isa, hook.target_entry_va)?;
            occupied.push(hook_range);
            staged.push((
                PatchRecordKind::BlHook,
                hook.label.clone(),
                hook.hook_va,
                encoded.to_vec(),
            ));
        }

        // 3. Commit atomically into a fresh in-RAM Vec<u8>.
        let mut buf = base.to_vec();
        let mut records = Vec::with_capacity(staged.len());
        for (kind, label, va, payload) in staged {
            let off = (va - layout.base_va) as usize;
            buf[off..off + payload.len()].copy_from_slice(&payload);
            records.push(AppliedPatchRecord {
                kind,
                label,
                va,
                byte_len: payload.len(),
                payload_sha256: sha256_hex(&payload),
            });
        }

        let mut patched = A7RtosImage::from_synthetic(layout.clone(), buf);
        patched.model = stock.model;
        let patched_sha256 = patched.sha256.clone();
        Ok(AppliedOverlay {
            image: patched,
            base_sha256: stock.sha256.clone(),
            patched_sha256,
            records,
        })
    }
}

fn validate_allowed_text(layout: &A7RtosLayout, range: AddrRange) -> Result<(), PatchError> {
    for &(zone, fence) in &layout.forbidden_zones {
        if fence.overlaps(range) {
            return Err(PatchError::ForbiddenZone {
                addr: range.start,
                end: range.end,
                zone,
            });
        }
    }
    if !layout.allowed_text_patch.contains_range(range)
        || !layout.text_range().contains_range(range)
    {
        return Err(PatchError::OutsideAllowedRegion {
            addr: range.start,
            end: range.end,
        });
    }
    Ok(())
}

fn check_no_overlap(occupied: &[AddrRange], candidate: AddrRange) -> Result<(), PatchError> {
    for &prev in occupied {
        if prev.overlaps(candidate) {
            return Err(PatchError::OverlappingPatch {
                addr: candidate.start,
                end: candidate.end,
                existing_addr: prev.start,
                existing_end: prev.end,
            });
        }
    }
    Ok(())
}

fn normalize_sha256_hex(raw: &str) -> Result<String, PatchError> {
    if raw.len() != 64 || !raw.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(PatchError::InvalidDigestHex {
            digest: raw.to_owned(),
        });
    }
    Ok(raw.to_ascii_lowercase())
}

/// Encodes a 4-byte little-endian ARMv7 `BL` or interworking `BLX (immediate)`
/// from `from_va` (in `from_isa`) to `target_entry_va` (bit 0 = Thumb target).
pub fn encode_branch_link(
    from_va: u32,
    from_isa: CaveIsa,
    target_entry_va: u32,
) -> Result<[u8; 4], PatchError> {
    let target_is_thumb = (target_entry_va & 1) != 0;
    let target_addr = target_entry_va & !1;
    let req_target_align = if target_is_thumb { 2 } else { 4 };
    if !(target_entry_va & !1).is_multiple_of(req_target_align)
        || (!target_is_thumb && !target_entry_va.is_multiple_of(4))
    {
        return Err(PatchError::MisalignedAddress {
            what: "target_va",
            addr: target_entry_va,
            required_align: req_target_align,
        });
    }

    match (from_isa, target_is_thumb) {
        // ARM -> ARM: BL (A1), PC = from_va + 8, range [-32 MiB, +32 MiB - 4].
        (CaveIsa::Arm, false) => {
            if !from_va.is_multiple_of(4) {
                return Err(PatchError::MisalignedAddress {
                    what: "hook_va",
                    addr: from_va,
                    required_align: 4,
                });
            }
            let pc = i64::from(from_va) + 8;
            let delta = i64::from(target_addr) - pc;
            if !(ARM_BL_MIN_DELTA..=ARM_BL_MAX_DELTA).contains(&delta) {
                return Err(PatchError::BranchOutOfRange {
                    isa: "arm_bl",
                    from_va,
                    target_va: target_entry_va,
                    delta,
                    min_delta: ARM_BL_MIN_DELTA,
                    max_delta: ARM_BL_MAX_DELTA,
                });
            }
            let imm24 = ((delta >> 2) as u32) & 0x00ff_ffff;
            Ok((0xeb00_0000 | imm24).to_le_bytes())
        }
        // ARM -> Thumb: BLX (A2), unconditional 0xFA | H<<24 | imm24.
        (CaveIsa::Arm, true) => {
            if !from_va.is_multiple_of(4) {
                return Err(PatchError::MisalignedAddress {
                    what: "hook_va",
                    addr: from_va,
                    required_align: 4,
                });
            }
            let pc = i64::from(from_va) + 8;
            let delta = i64::from(target_addr) - pc;
            if !(ARM_BL_MIN_DELTA..=ARM_BLX_MAX_DELTA).contains(&delta) {
                return Err(PatchError::BranchOutOfRange {
                    isa: "arm_blx",
                    from_va,
                    target_va: target_entry_va,
                    delta,
                    min_delta: ARM_BL_MIN_DELTA,
                    max_delta: ARM_BLX_MAX_DELTA,
                });
            }
            let h = ((delta >> 1) as u32) & 1;
            let imm24 = ((delta >> 2) as u32) & 0x00ff_ffff;
            Ok((0xfa00_0000 | (h << 24) | imm24).to_le_bytes())
        }
        // Thumb-2 -> Thumb: 32-bit BL (T1), PC = from_va + 4, range [-16 MiB, +16 MiB - 2].
        (CaveIsa::Thumb2, true) => {
            if !from_va.is_multiple_of(2) {
                return Err(PatchError::MisalignedAddress {
                    what: "hook_va",
                    addr: from_va,
                    required_align: 2,
                });
            }
            let pc = i64::from(from_va) + 4;
            let delta = i64::from(target_addr) - pc;
            if !(THUMB2_BL_MIN_DELTA..=THUMB2_BL_MAX_DELTA).contains(&delta) {
                return Err(PatchError::BranchOutOfRange {
                    isa: "thumb2_bl",
                    from_va,
                    target_va: target_entry_va,
                    delta,
                    min_delta: THUMB2_BL_MIN_DELTA,
                    max_delta: THUMB2_BL_MAX_DELTA,
                });
            }
            let s = ((delta >> 24) as u32) & 1;
            let i1 = ((delta >> 23) as u32) & 1;
            let i2 = ((delta >> 22) as u32) & 1;
            let imm10 = ((delta >> 12) as u32) & 0x3ff;
            let imm11 = ((delta >> 1) as u32) & 0x7ff;
            let j1 = (!(i1 ^ s)) & 1;
            let j2 = (!(i2 ^ s)) & 1;
            let hw1 = (0xf000 | (s << 10) | imm10) as u16;
            let hw2 = (0xd000 | (j1 << 13) | (j2 << 11) | imm11) as u16;
            let [a, b] = hw1.to_le_bytes();
            let [c, d] = hw2.to_le_bytes();
            Ok([a, b, c, d])
        }
        // Thumb-2 -> ARM: 32-bit BLX (T2), base = Align(from_va + 4, 4), target 4B-aligned.
        (CaveIsa::Thumb2, false) => {
            if !from_va.is_multiple_of(2) {
                return Err(PatchError::MisalignedAddress {
                    what: "hook_va",
                    addr: from_va,
                    required_align: 2,
                });
            }
            let aligned_pc = (i64::from(from_va) + 4) & !3;
            let delta = i64::from(target_addr) - aligned_pc;
            if !(THUMB2_BL_MIN_DELTA..=THUMB2_BLX_MAX_DELTA).contains(&delta) || (delta & 3) != 0 {
                return Err(PatchError::BranchOutOfRange {
                    isa: "thumb2_blx",
                    from_va,
                    target_va: target_entry_va,
                    delta,
                    min_delta: THUMB2_BL_MIN_DELTA,
                    max_delta: THUMB2_BLX_MAX_DELTA,
                });
            }
            let s = ((delta >> 24) as u32) & 1;
            let i1 = ((delta >> 23) as u32) & 1;
            let i2 = ((delta >> 22) as u32) & 1;
            let imm10h = ((delta >> 12) as u32) & 0x3ff;
            let imm10l = ((delta >> 2) as u32) & 0x3ff;
            let j1 = (!(i1 ^ s)) & 1;
            let j2 = (!(i2 ^ s)) & 1;
            let hw1 = (0xf000 | (s << 10) | imm10h) as u16;
            let hw2 = (0xc000 | (j1 << 13) | (j2 << 11) | (imm10l << 1)) as u16;
            let [a, b] = hw1.to_le_bytes();
            let [c, d] = hw2.to_le_bytes();
            Ok([a, b, c, d])
        }
    }
}
