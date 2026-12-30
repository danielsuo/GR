//! Validated, deterministic patch-set descriptors for Ricoh GR IV `v1.21`
//! (`RTOS` hook hunks, `AP=6` RO+X code-cave blobs, and `INITFS` overlays).

use super::constants::{
    ALLOWED_RTOS_CAVE_REGIONS, EMMC_SECTOR_BYTES, FORBIDDEN_RTOS_VA_RANGES,
    INITFS_MAX_OVERLAY_FILE_LEN, RTOS_MAX_LEN, RTOS_STOCK_END_VA, RTOS_STOCK_LEN,
};
use super::error::{Gr4CfwError, Result};
use super::release_v1::{AF_CAMD_INITFS_PATH, PINNED_AF_CAMD_SHA256};
use crate::catalog::{COMMON_BLOCKED_FLASH_DEVICES, COMMON_BLOCKED_FLASH_TOOLS};
use crate::targets::ricoh_gr::{sha256_hex, RTOS_LOAD_VA};
use gr_fw_hooks::targets::ricoh_gr4_cfw_wifi::is_fenced_firmware_path;
use serde::{Deserialize, Serialize};

/// Maximum number of `RTOS` hook hunks in a single [`PatchSet`].
pub const MAX_RTOS_HUNKS: usize = 1024;
/// Maximum byte length of a single [`RtosHunk`].
pub const MAX_RTOS_HUNK_BYTES: usize = 65_536;
/// Maximum number of `RTOS` cave blobs in a single [`PatchSet`].
pub const MAX_RTOS_CAVES: usize = 64;
/// Maximum number of `INITFS` overlay operations in a single [`PatchSet`].
pub const MAX_INITFS_OVERLAYS: usize = 256;
/// Maximum SquashFS 4.0 filename component length (bytes).
pub const SQUASHFS_MAX_NAME_LEN: usize = 256;
/// Maximum relative path length for an `INITFS` overlay (bytes).
pub const MAX_OVERLAY_PATH_LEN: usize = 4096;

/// Immutable `INITFS` files that overlays may never replace or add.
const PROTECTED_INITFS_PATHS: &[&str] = &[
    "lib/firmware/regulatory.db",
    "lib/firmware/regulatory.db.p7s",
];

/// Feature pillar owning an [`RtosHunk`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PatchPillar {
    Core,
    Autofocus,
    InstantUi,
    Battery,
    Wifi,
}

/// In-place `RTOS` patch hunk with exact stock pre-image verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RtosHunk {
    pub name: String,
    pub pillar: PatchPillar,
    pub va: u32,
    pub expected_stock: Vec<u8>,
    pub replacement: Vec<u8>,
}

/// Clean-room code/rodata blob placed in `CAVE_B`, `CAVE_A`, or `RO_EXT`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RtosCaveBlob {
    pub name: String,
    pub va: u32,
    pub bytes: Vec<u8>,
}

/// Validated clean-room `INITFS` SquashFS 4.0 overlay operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum InitfsOverlay {
    /// Replace the contents (and optionally 9-bit POSIX mode) of an existing
    /// regular file. Preserves `uid`, `gid`, `mtime`, and existing `mode` when
    /// `mode` is `None`.
    ReplaceFile {
        path: String,
        content: Vec<u8>,
        mode: Option<u16>,
    },
    /// Add a new regular file under an existing directory (or create missing
    /// parent directories with mode `0o755` when `create_parent_dirs` is set).
    AddFile {
        path: String,
        content: Vec<u8>,
        mode: u16,
        create_parent_dirs: bool,
    },
}

impl InitfsOverlay {
    pub fn path(&self) -> &str {
        match self {
            Self::ReplaceFile { path, .. } | Self::AddFile { path, .. } => path,
        }
    }

    pub fn content(&self) -> &[u8] {
        match self {
            Self::ReplaceFile { content, .. } | Self::AddFile { content, .. } => content,
        }
    }

    pub fn mode(&self) -> Option<u16> {
        match self {
            Self::ReplaceFile { mode, .. } => *mode,
            Self::AddFile { mode, .. } => Some(*mode),
        }
    }
}

/// Complete, sorted, non-overlapping patch set for Ricoh GR IV `v1.21`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PatchSet {
    pub label: String,
    pub rtos_hunks: Vec<RtosHunk>,
    pub rtos_caves: Vec<RtosCaveBlob>,
    pub initfs_overlays: Vec<InitfsOverlay>,
}

/// Summary produced by [`PatchSet::validate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidatedPatchLayout {
    pub target_rtos_len: usize,
    pub rtos_growth_bytes: usize,
    pub total_hunk_bytes: usize,
    pub total_cave_bytes: usize,
    pub uses_ro_ext: bool,
    pub overlay_count: usize,
}

/// Returns the first forbidden `RTOS` VA range overlapping `[start_va, end_va)`.
pub fn find_forbidden_va_overlap(
    start_va: u32,
    end_va: u32,
) -> Option<&'static super::constants::ForbiddenVaRange> {
    if start_va >= end_va {
        return None;
    }
    FORBIDDEN_RTOS_VA_RANGES
        .iter()
        .find(|r| r.overlaps(start_va, end_va))
}

fn align_up_sector(len: usize) -> usize {
    len.div_ceil(EMMC_SECTOR_BYTES) * EMMC_SECTOR_BYTES
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

fn contains_ascii_token(haystack: &[u8], token: &[u8]) -> bool {
    if token.is_empty() || haystack.len() < token.len() {
        return false;
    }
    for (idx, win) in haystack.windows(token.len()).enumerate() {
        if win.eq_ignore_ascii_case(token) {
            let left_ok = idx == 0 || !is_ident_byte(haystack[idx - 1]);
            let right_ok =
                idx + token.len() == haystack.len() || !is_ident_byte(haystack[idx + token.len()]);
            if left_ok && right_ok {
                return true;
            }
        }
    }
    false
}

/// Validates a single [`InitfsOverlay`] path, mode, size, and payload against
/// traversal, device-node tampering, regulatory-DB, and flash-tool fences.
pub fn validate_initfs_overlay(overlay: &InitfsOverlay) -> Result<()> {
    let path = overlay.path();
    if path.is_empty() || path.len() > MAX_OVERLAY_PATH_LEN {
        return Err(Gr4CfwError::OverlayRejected(format!(
            "overlay path length {} out of range 1..={MAX_OVERLAY_PATH_LEN}",
            path.len()
        )));
    }
    if path.contains('\0') {
        return Err(Gr4CfwError::OverlayRejected(
            "overlay path contains NUL byte".to_owned(),
        ));
    }
    if path.starts_with('/') {
        return Err(Gr4CfwError::OverlayRejected(format!(
            "overlay path `{path}` must be relative (no leading `/`)"
        )));
    }
    if path.ends_with('/') {
        return Err(Gr4CfwError::OverlayRejected(format!(
            "overlay path `{path}` must not have a trailing `/`"
        )));
    }
    if path.contains('\\') {
        return Err(Gr4CfwError::OverlayRejected(format!(
            "overlay path `{path}` must not contain `\\`"
        )));
    }
    if path.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(Gr4CfwError::OverlayRejected(format!(
            "overlay path `{path}` contains ASCII control character"
        )));
    }

    let mut first_seg: Option<&str> = None;
    let mut last_seg = "";
    for seg in path.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(Gr4CfwError::OverlayRejected(format!(
                "overlay path `{path}` contains invalid segment `{seg}`"
            )));
        }
        if seg.len() > SQUASHFS_MAX_NAME_LEN {
            return Err(Gr4CfwError::OverlayRejected(format!(
                "overlay path component `{seg}` exceeds {SQUASHFS_MAX_NAME_LEN} bytes"
            )));
        }
        if first_seg.is_none() {
            first_seg = Some(seg);
        }
        last_seg = seg;
    }

    if matches!(first_seg, Some("dev" | "proc" | "sys")) {
        return Err(Gr4CfwError::OverlayRejected(format!(
            "overlay path `{path}` targets protected virtual/device tree"
        )));
    }
    if PROTECTED_INITFS_PATHS.contains(&path) || is_fenced_firmware_path(path) {
        return Err(Gr4CfwError::OverlayRejected(format!(
            "overlay path `{path}` is a protected lib/firmware regulatory or radio firmware file"
        )));
    }

    let abs_path = format!("/{path}");
    for dev in COMMON_BLOCKED_FLASH_DEVICES {
        if abs_path.starts_with(dev) {
            return Err(Gr4CfwError::OverlayRejected(format!(
                "overlay path `{path}` matches blocked flash device `{dev}`"
            )));
        }
    }
    for tool in COMMON_BLOCKED_FLASH_TOOLS {
        if last_seg.eq_ignore_ascii_case(tool) {
            return Err(Gr4CfwError::OverlayRejected(format!(
                "overlay path `{path}` installs blocked flash tool `{tool}`"
            )));
        }
    }

    if let Some(mode) = overlay.mode() {
        if mode & !0o0777 != 0 {
            return Err(Gr4CfwError::OverlayRejected(format!(
                "overlay `{path}` mode 0o{mode:o} sets disallowed bits outside 0o0777"
            )));
        }
    }

    let content = overlay.content();
    if content.len() > INITFS_MAX_OVERLAY_FILE_LEN {
        return Err(Gr4CfwError::LimitExceeded {
            component: "INITFS overlay file",
            actual: content.len(),
            limit: INITFS_MAX_OVERLAY_FILE_LEN,
        });
    }
    // The exact SHA-256-pinned clean-room `af-camd` binary embeds its own
    // `fw/hil/ricoh-gr-iv/src/manifest.rs` zero-flash path-refusal denylist
    // (strings such as `/dev/mtd` and `/dev/mmcblk0` used strictly to reject
    // flash paths). Exempt ONLY that exact `(path, sha256)` from the device
    // substring check; flash-tool tokens, path, mode, and size stay enforced.
    let is_pinned_af_camd = path == AF_CAMD_INITFS_PATH
        && PINNED_AF_CAMD_SHA256.len() == 64
        && sha256_hex(content) == PINNED_AF_CAMD_SHA256;
    if !is_pinned_af_camd {
        for dev in COMMON_BLOCKED_FLASH_DEVICES {
            if contains_bytes(content, dev.as_bytes()) {
                return Err(Gr4CfwError::OverlayRejected(format!(
                    "overlay `{path}` content references blocked flash device `{dev}`"
                )));
            }
        }
    }
    for tool in COMMON_BLOCKED_FLASH_TOOLS {
        if contains_ascii_token(content, tool.as_bytes()) {
            return Err(Gr4CfwError::OverlayRejected(format!(
                "overlay `{path}` content references blocked flash tool `{tool}`"
            )));
        }
    }

    Ok(())
}

impl PatchSet {
    /// Creates an empty (identity / lossless stock repack) patch set.
    pub fn empty() -> Self {
        Self {
            label: "stock-v1.21-identity".to_owned(),
            rtos_hunks: Vec::new(),
            rtos_caves: Vec::new(),
            initfs_overlays: Vec::new(),
        }
    }

    /// Validates ordering, disjointness, bounds, cave placement, forbidden
    /// `RTOS` VA fences, and `INITFS` overlay safety without reading firmware.
    pub fn validate(&self) -> Result<ValidatedPatchLayout> {
        if self.rtos_hunks.len() > MAX_RTOS_HUNKS {
            return Err(Gr4CfwError::PatchSetInvalid(format!(
                "too many RTOS hunks: {} > {MAX_RTOS_HUNKS}",
                self.rtos_hunks.len()
            )));
        }
        if self.rtos_caves.len() > MAX_RTOS_CAVES {
            return Err(Gr4CfwError::PatchSetInvalid(format!(
                "too many RTOS cave blobs: {} > {MAX_RTOS_CAVES}",
                self.rtos_caves.len()
            )));
        }
        if self.initfs_overlays.len() > MAX_INITFS_OVERLAYS {
            return Err(Gr4CfwError::PatchSetInvalid(format!(
                "too many INITFS overlays: {} > {MAX_INITFS_OVERLAYS}",
                self.initfs_overlays.len()
            )));
        }

        let mut prev_hunk: Option<(u32, u32, &str)> = None;
        let mut total_hunk_bytes = 0usize;
        for hunk in &self.rtos_hunks {
            if hunk.name.trim().is_empty() {
                return Err(Gr4CfwError::PatchSetInvalid(
                    "RTOS hunk name must be non-empty".to_owned(),
                ));
            }
            if hunk.expected_stock.is_empty() {
                return Err(Gr4CfwError::PatchSetInvalid(format!(
                    "RTOS hunk `{}` must be non-empty",
                    hunk.name
                )));
            }
            if hunk.expected_stock.len() != hunk.replacement.len() {
                return Err(Gr4CfwError::PatchSetInvalid(format!(
                    "RTOS hunk `{}` length mismatch: expected_stock={} != replacement={}",
                    hunk.name,
                    hunk.expected_stock.len(),
                    hunk.replacement.len()
                )));
            }
            if hunk.replacement.len() > MAX_RTOS_HUNK_BYTES {
                return Err(Gr4CfwError::LimitExceeded {
                    component: "RTOS hunk",
                    actual: hunk.replacement.len(),
                    limit: MAX_RTOS_HUNK_BYTES,
                });
            }
            let len_u32 = u32::try_from(hunk.replacement.len()).map_err(|_| {
                Gr4CfwError::PatchSetInvalid("RTOS hunk length overflow".to_owned())
            })?;
            let end_va = hunk
                .va
                .checked_add(len_u32)
                .ok_or_else(|| Gr4CfwError::PatchSetInvalid("RTOS hunk VA overflow".to_owned()))?;
            if hunk.va < RTOS_LOAD_VA || end_va > RTOS_STOCK_END_VA {
                return Err(Gr4CfwError::PatchSetInvalid(format!(
                    "RTOS hunk `{}` (0x{:08x}..0x{end_va:08x}) is outside stock RTOS 0x{RTOS_LOAD_VA:08x}..0x{RTOS_STOCK_END_VA:08x}",
                    hunk.name, hunk.va
                )));
            }
            if let Some(fence) = find_forbidden_va_overlap(hunk.va, end_va) {
                return Err(Gr4CfwError::ForbiddenVaOverlap {
                    name: hunk.name.clone(),
                    start_va: hunk.va,
                    end_va,
                    fence: fence.name,
                    fence_start: fence.start_va,
                    fence_end: fence.end_va,
                });
            }
            if let Some(cave) = ALLOWED_RTOS_CAVE_REGIONS
                .iter()
                .find(|c| c.overlaps(hunk.va, end_va))
            {
                return Err(Gr4CfwError::PatchSetInvalid(format!(
                    "RTOS hunk `{}` overlaps cave region `{}`; use RtosCaveBlob instead",
                    hunk.name, cave.name
                )));
            }
            if let Some((prev_va, prev_end, prev_name)) = prev_hunk {
                if hunk.va <= prev_va {
                    return Err(Gr4CfwError::PatchSetInvalid(format!(
                        "RTOS hunks must be strictly sorted by VA: `{}` (0x{:08x}) after `{prev_name}` (0x{prev_va:08x})",
                        hunk.name, hunk.va
                    )));
                }
                if hunk.va < prev_end {
                    return Err(Gr4CfwError::PatchSetInvalid(format!(
                        "RTOS hunk `{}` (0x{:08x}) overlaps `{prev_name}` (ends 0x{prev_end:08x})",
                        hunk.name, hunk.va
                    )));
                }
            }
            prev_hunk = Some((hunk.va, end_va, &hunk.name));
            total_hunk_bytes += hunk.replacement.len();
        }

        let mut prev_cave: Option<(u32, u32, &str)> = None;
        let mut total_cave_bytes = 0usize;
        let mut max_end_va = RTOS_STOCK_END_VA;
        let mut uses_ro_ext = false;
        for cave in &self.rtos_caves {
            if cave.name.trim().is_empty() {
                return Err(Gr4CfwError::PatchSetInvalid(
                    "RTOS cave blob name must be non-empty".to_owned(),
                ));
            }
            if cave.bytes.is_empty() {
                return Err(Gr4CfwError::PatchSetInvalid(format!(
                    "RTOS cave blob `{}` must be non-empty",
                    cave.name
                )));
            }
            if !cave.va.is_multiple_of(4) {
                return Err(Gr4CfwError::PatchSetInvalid(format!(
                    "RTOS cave blob `{}` VA 0x{:08x} must be 4-byte aligned",
                    cave.name, cave.va
                )));
            }
            let len_u32 = u32::try_from(cave.bytes.len()).map_err(|_| {
                Gr4CfwError::PatchSetInvalid("RTOS cave length overflow".to_owned())
            })?;
            let end_va = cave
                .va
                .checked_add(len_u32)
                .ok_or_else(|| Gr4CfwError::PatchSetInvalid("RTOS cave VA overflow".to_owned()))?;
            if let Some(fence) = find_forbidden_va_overlap(cave.va, end_va) {
                return Err(Gr4CfwError::ForbiddenVaOverlap {
                    name: cave.name.clone(),
                    start_va: cave.va,
                    end_va,
                    fence: fence.name,
                    fence_start: fence.start_va,
                    fence_end: fence.end_va,
                });
            }
            let region = ALLOWED_RTOS_CAVE_REGIONS
                .iter()
                .find(|r| r.contains_span(cave.va, end_va))
                .ok_or_else(|| {
                    Gr4CfwError::PatchSetInvalid(format!(
                        "RTOS cave blob `{}` (0x{:08x}..0x{end_va:08x}) is outside allowlisted CAVE_B, CAVE_A, and RO_EXT",
                        cave.name, cave.va
                    ))
                })?;
            if !region.in_stock_image {
                uses_ro_ext = true;
                if end_va > max_end_va {
                    max_end_va = end_va;
                }
            }
            if let Some((prev_va, prev_end, prev_name)) = prev_cave {
                if cave.va <= prev_va {
                    return Err(Gr4CfwError::PatchSetInvalid(format!(
                        "RTOS cave blobs must be strictly sorted by VA: `{}` (0x{:08x}) after `{prev_name}` (0x{prev_va:08x})",
                        cave.name, cave.va
                    )));
                }
                if cave.va < prev_end {
                    return Err(Gr4CfwError::PatchSetInvalid(format!(
                        "RTOS cave blob `{}` (0x{:08x}) overlaps `{prev_name}` (ends 0x{prev_end:08x})",
                        cave.name, cave.va
                    )));
                }
            }
            prev_cave = Some((cave.va, end_va, &cave.name));
            total_cave_bytes += cave.bytes.len();
        }

        let target_rtos_len = if uses_ro_ext {
            align_up_sector((max_end_va - RTOS_LOAD_VA) as usize)
        } else {
            RTOS_STOCK_LEN
        };
        if target_rtos_len > RTOS_MAX_LEN {
            return Err(Gr4CfwError::LimitExceeded {
                component: "RTOS payload (L1 MMU AP=6 RO+X cap)",
                actual: target_rtos_len,
                limit: RTOS_MAX_LEN,
            });
        }

        let mut prev_path: Option<&str> = None;
        for ov in &self.initfs_overlays {
            validate_initfs_overlay(ov)?;
            let p = ov.path();
            if let Some(prev) = prev_path {
                if p == prev {
                    return Err(Gr4CfwError::OverlayRejected(format!(
                        "duplicate INITFS overlay path `{p}`"
                    )));
                }
                if p < prev {
                    return Err(Gr4CfwError::OverlayRejected(format!(
                        "INITFS overlays must be strictly sorted by path: `{p}` after `{prev}`"
                    )));
                }
            }
            prev_path = Some(p);
        }

        Ok(ValidatedPatchLayout {
            target_rtos_len,
            rtos_growth_bytes: target_rtos_len - RTOS_STOCK_LEN,
            total_hunk_bytes,
            total_cave_bytes,
            uses_ro_ext,
            overlay_count: self.initfs_overlays.len(),
        })
    }
}

/// Applies a validated [`PatchSet`]'s `RTOS` hunks and cave blobs to a stock
/// `RTOS` payload, checking every pre-image and zero-filled cave span.
///
/// When `RO_EXT` blobs are present, the output is zero-extended to a 512-byte
/// eMMC sector boundary (keeping the `0x5440_ce00..0x5440_f000` guard and all
/// unused gaps zero-filled).
pub fn apply_rtos_patches(
    stock_rtos: &[u8],
    patchset: &PatchSet,
) -> Result<(Vec<u8>, ValidatedPatchLayout)> {
    if stock_rtos.len() != RTOS_STOCK_LEN {
        return Err(Gr4CfwError::SizeMismatch {
            component: "stock RTOS payload",
            expected: RTOS_STOCK_LEN,
            actual: stock_rtos.len(),
        });
    }
    let layout = patchset.validate()?;

    for hunk in &patchset.rtos_hunks {
        let off = (hunk.va - RTOS_LOAD_VA) as usize;
        let actual = &stock_rtos[off..off + hunk.expected_stock.len()];
        if let Some(pos) = actual
            .iter()
            .zip(&hunk.expected_stock)
            .position(|(a, e)| a != e)
        {
            return Err(Gr4CfwError::PreImageMismatch {
                name: hunk.name.clone(),
                va: hunk.va + pos as u32,
                offset: pos,
            });
        }
    }

    for cave in &patchset.rtos_caves {
        if cave.va < RTOS_STOCK_END_VA {
            let off = (cave.va - RTOS_LOAD_VA) as usize;
            let span = &stock_rtos[off..off + cave.bytes.len()];
            if let Some((pos, &byte)) = span.iter().enumerate().find(|(_, &b)| b != 0) {
                return Err(Gr4CfwError::NonZeroCaveByte {
                    name: cave.name.clone(),
                    va: cave.va + pos as u32,
                    byte,
                });
            }
        }
    }

    let mut out = Vec::with_capacity(layout.target_rtos_len);
    out.extend_from_slice(stock_rtos);
    if layout.target_rtos_len > RTOS_STOCK_LEN {
        out.resize(layout.target_rtos_len, 0);
    }

    for hunk in &patchset.rtos_hunks {
        let off = (hunk.va - RTOS_LOAD_VA) as usize;
        out[off..off + hunk.replacement.len()].copy_from_slice(&hunk.replacement);
    }
    for cave in &patchset.rtos_caves {
        let off = (cave.va - RTOS_LOAD_VA) as usize;
        out[off..off + cave.bytes.len()].copy_from_slice(&cave.bytes);
    }

    Ok((out, layout))
}
