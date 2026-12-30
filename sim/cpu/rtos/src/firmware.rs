//! Ricoh GR target-family fixture loader: read-only `A7RTOS` firmware slice
//! loading, SHA-256 verification, memory-map descriptors, and GR III `v2.21` /
//! GR IIIx `v1.71` AF parity checks (scoped strictly to `ricoh-gr-iii`,
//! `ricoh-gr-iiix`, and `ricoh-gr-iv`).

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::FirmwareError;

/// Canonical 4 KiB page size used by Unicorn and the SC2000A ARMv7 MMU.
pub const PAGE_SIZE: u32 = 0x1000;

/// Environment variable pointing to the read-only directory containing
/// `gr3_full.bin`, `gr3x_full.bin`, and `gr4_full.bin`.
pub const GR_FW_DIR_ENV: &str = "GR_FW_DIR";

/// Half-open 32-bit guest virtual address interval `[start, end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AddrRange {
    pub start: u32,
    pub end: u32,
}

impl AddrRange {
    pub const fn new(start: u32, end: u32) -> Self {
        assert!(start < end);
        Self { start, end }
    }

    pub const fn from_start_len(start: u32, len: u32) -> Option<Self> {
        if len == 0 {
            return None;
        }
        match start.checked_add(len) {
            Some(end) => Some(Self { start, end }),
            None => None,
        }
    }

    pub const fn len(self) -> u32 {
        self.end - self.start
    }

    pub const fn is_empty(self) -> bool {
        self.start >= self.end
    }

    pub const fn contains_addr(self, addr: u32) -> bool {
        addr >= self.start && addr < self.end
    }

    pub const fn contains_range(self, inner: Self) -> bool {
        inner.start >= self.start && inner.end <= self.end
    }

    pub const fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

/// Supported stock Ricoh GR firmware images (verified read-only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FirmwareModel {
    Gr3V221,
    Gr3xV171,
    Gr4V121,
}

/// Runtime Ricoh project ID selecting GR III (`KB588`, 18.3 mm) vs GR IIIx
/// (`KB609`, 26.1 mm) inside the unified GR III / GR IIIx `A7RTOS` binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum ProjectId {
    Kb588Gr3 = 588,
    Kb609Gr3x = 609,
}

impl ProjectId {
    pub const fn code(self) -> u32 {
        self as u32
    }

    /// Stock `SystemConfig` internal enum stored at `0x55018d38` (`1` = KB588,
    /// `0` = KB609, `2` = uninitialized `ProjectType_Max`).
    pub const fn expected_project_type_enum(self) -> u8 {
        match self {
            Self::Kb588Gr3 => 1,
            Self::Kb609Gr3x => 0,
        }
    }

    /// Stock `CommonPropertyManager::GetFocalLengthMmWithOutAdapter` result.
    pub const fn expected_focal_length_mm(self) -> f32 {
        match self {
            Self::Kb588Gr3 => 18.3,
            Self::Kb609Gr3x => 26.1,
        }
    }
}

/// Static memory layout & safety boundaries for an `A7RTOS` image (or a
/// synthetic test image).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct A7RtosLayout {
    pub name: &'static str,
    pub base_va: u32,
    pub image_size: u32,
    /// Executable `.text` extent `[base_va, text_end_va)` mapped `PROT_READ | PROT_EXEC`.
    pub text_end_va: u32,
    /// Load address (inside `.rodata`/image tail) of initialized `.data`.
    pub data_lma_va: u32,
    /// Runtime virtual address of initialized `.data` (mapped `PROT_READ | PROT_WRITE`).
    pub data_vma_va: u32,
    /// Exact byte size of initialized `.data`.
    pub data_size: u32,
    /// Runtime `[start, end)` of zero-initialized `.bss` (mapped `PROT_READ | PROT_WRITE`).
    pub bss_range: Option<AddrRange>,
    /// Allowed executable patch range within `.text` (must still exclude `forbidden_zones`).
    pub allowed_text_patch: AddrRange,
    /// Hard-fenced sub-ranges inside `A7RTOS` that may never be patched (e.g.
    /// ARM exception vectors, firmware header, L1 MMU translation table).
    pub forbidden_zones: Vec<(&'static str, AddrRange)>,
    /// Verified free executable code-cave windows (still verified byte-for-byte
    /// as uniform `0x00`/`0xFF` before accepting any cave splice).
    pub cave_windows: Vec<AddrRange>,
    /// Nominal Cortex-A7 core clock in MHz (for cycle-to-microsecond budgets).
    pub cpu_mhz: u32,
}

impl A7RtosLayout {
    pub fn image_range(&self) -> AddrRange {
        AddrRange::new(self.base_va, self.base_va + self.image_size)
    }

    pub fn text_range(&self) -> AddrRange {
        AddrRange::new(self.base_va, self.text_end_va)
    }

    pub fn rodata_range(&self) -> Option<AddrRange> {
        let end = self.base_va + self.image_size;
        (self.text_end_va < end).then(|| AddrRange::new(self.text_end_va, end))
    }
}

/// Verified unpack parameters and SHA-256 digests for stock firmware images.
#[derive(Debug, Clone)]
pub struct FirmwareSpec {
    pub model: FirmwareModel,
    pub unpacked_filename: &'static str,
    pub rtos_file_offset: usize,
    pub expected_rtos_sha256: &'static str,
    pub layout: A7RtosLayout,
}

impl FirmwareModel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gr3V221 => "gr3_v221",
            Self::Gr3xV171 => "gr3x_v171",
            Self::Gr4V121 => "gr4_v121",
        }
    }

    /// Verified metadata for each supported stock firmware.
    pub fn spec(self) -> FirmwareSpec {
        match self {
            Self::Gr3V221 => FirmwareSpec {
                model: self,
                unpacked_filename: "gr3_full.bin",
                rtos_file_offset: 0x0001_0870,
                expected_rtos_sha256:
                    "9117ae44764d6c542c2b8d1b138a6132261125873c7d77f571277767279463b7",
                layout: gr3_family_layout("gr3_v221"),
            },
            Self::Gr3xV171 => FirmwareSpec {
                model: self,
                unpacked_filename: "gr3x_full.bin",
                rtos_file_offset: 0x0001_0870,
                expected_rtos_sha256:
                    "2ba5e74c6b1564c5787c068d46bdf90b7571b497d2d543309e7a930b98e5b75c",
                layout: gr3_family_layout("gr3x_v171"),
            },
            Self::Gr4V121 => FirmwareSpec {
                model: self,
                unpacked_filename: "gr4_full.bin",
                rtos_file_offset: 0x0001_7d28,
                expected_rtos_sha256:
                    "23b992203f1afe23b7deebcec97a076a58714be5ea13143f74ff96c20851ef11",
                layout: A7RtosLayout {
                    name: "gr4_v121",
                    base_va: 0x5300_0000,
                    image_size: 0x0140_ce00, // 21,024,256 B
                    text_end_va: 0x53b7_5000,
                    data_lma_va: 0x543b_4900,
                    data_vma_va: 0x5500_0000,
                    data_size: 0x0005_8500,
                    bss_range: Some(AddrRange::new(0x5505_8500, 0x5583_9014)),
                    allowed_text_patch: AddrRange::new(0x5300_0d50, 0x53b7_5000),
                    forbidden_zones: vec![
                        (
                            "boot_vectors_and_header",
                            AddrRange::new(0x5300_0000, 0x5300_0d50),
                        ),
                        (
                            "firmware_id_header",
                            AddrRange::new(0x5300_2000, 0x5300_2200),
                        ),
                        (
                            "l1_mmu_translation_table",
                            AddrRange::new(0x5300_4000, 0x5300_8000),
                        ),
                    ],
                    cave_windows: vec![
                        AddrRange::new(0x5300_0d50, 0x5300_2000), // CAVE_B (4,784 B)
                        AddrRange::new(0x5300_2200, 0x5300_4000), // CAVE_A (7,680 B)
                    ],
                    cpu_mhz: 800,
                },
            },
        }
    }
}

fn gr3_family_layout(name: &'static str) -> A7RtosLayout {
    A7RtosLayout {
        name,
        base_va: 0x5300_0000,
        image_size: 0x010b_e940, // 17,557,824 B
        text_end_va: 0x538f_5000,
        data_lma_va: 0x5408_4640,
        data_vma_va: 0x5500_0000,
        data_size: 0x0003_a300,
        bss_range: Some(AddrRange::new(0x5503_a300, 0x5580_3ef4)),
        allowed_text_patch: AddrRange::new(0x5300_2200, 0x538f_5000),
        forbidden_zones: vec![
            (
                "boot_vectors_and_header",
                AddrRange::new(0x5300_0000, 0x5300_2200),
            ),
            (
                "l1_mmu_translation_table",
                AddrRange::new(0x5300_4000, 0x5300_8000),
            ),
        ],
        cave_windows: vec![AddrRange::new(0x5300_2200, 0x5300_4000)],
        cpu_mhz: 600,
    }
}

/// Verified, immutable in-memory `A7RTOS` slice. Never written back to disk.
#[derive(Debug, Clone)]
pub struct A7RtosImage {
    pub model: Option<FirmwareModel>,
    pub layout: A7RtosLayout,
    pub sha256: String,
    bytes: Arc<[u8]>,
}

/// Summary of the GR III `v2.21` vs GR IIIx `v1.71` `A7RTOS` parity audit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gr3ParityReport {
    pub total_rtos_bytes: usize,
    pub total_differing_bytes: usize,
    pub af_text_range: AddrRange,
    pub af_text_sha256: String,
    pub af_rodata_range: AddrRange,
    pub af_rodata_sha256: String,
    pub differing_vas: Vec<u32>,
}

/// Verified SHA-256 of the unified GR III / GR IIIx AF/Lens `.text` window
/// `[0x533e0000, 0x536b0000)` (`2,949,120` bytes — 0 differing bytes).
pub const GR3_UNIFIED_AF_TEXT_RANGE: AddrRange = AddrRange::new(0x533e_0000, 0x536b_0000);
pub const GR3_UNIFIED_AF_TEXT_SHA256: &str =
    "723fd5ead035dba135e7c9b0e0030ac0ee036273a00d5dfcb1af9ed203a2835f";
/// Unified AF/Lens `.rodata` window `[0x53c10000, 0x53d60000)` — 0 differing bytes.
pub const GR3_UNIFIED_AF_RODATA_RANGE: AddrRange = AddrRange::new(0x53c1_0000, 0x53d6_0000);

impl A7RtosImage {
    /// Loads and SHA-256-verifies `model`'s `A7RTOS` slice from `fw_dir` in
    /// strictly read-only mode.
    pub fn load_from_dir(model: FirmwareModel, fw_dir: &Path) -> Result<Self, FirmwareError> {
        let spec = model.spec();
        let path = fw_dir.join(spec.unpacked_filename);
        Self::load_from_file(model, &path)
    }

    /// Loads and SHA-256-verifies `model`'s `A7RTOS` slice from an explicit
    /// read-only unpacked firmware file path.
    pub fn load_from_file(model: FirmwareModel, path: &Path) -> Result<Self, FirmwareError> {
        let spec = model.spec();
        let raw = fs::read(path).map_err(|source| FirmwareError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let offset = spec.rtos_file_offset;
        let size = spec.layout.image_size as usize;
        let end = offset.checked_add(size).ok_or(FirmwareError::Truncated {
            model: model.as_str(),
            file_len: raw.len(),
            offset,
            size,
        })?;
        if raw.len() < end {
            return Err(FirmwareError::Truncated {
                model: model.as_str(),
                file_len: raw.len(),
                offset,
                size,
            });
        }
        Self::from_rtos_bytes(model, &raw[offset..end])
    }

    /// Wraps an already-sliced `A7RTOS` partition buffer (e.g. from `fw/`),
    /// enforcing exact length and SHA-256 verification before returning.
    pub fn from_rtos_bytes(model: FirmwareModel, slice: &[u8]) -> Result<Self, FirmwareError> {
        let spec = model.spec();
        let size = spec.layout.image_size as usize;
        if slice.len() != size {
            return Err(FirmwareError::Truncated {
                model: model.as_str(),
                file_len: slice.len(),
                offset: 0,
                size,
            });
        }
        let actual = sha256_hex(slice);
        if actual != spec.expected_rtos_sha256 {
            return Err(FirmwareError::Sha256Mismatch {
                model: model.as_str(),
                expected: spec.expected_rtos_sha256,
                actual,
            });
        }
        Ok(Self {
            model: Some(model),
            layout: spec.layout,
            sha256: actual,
            bytes: Arc::from(slice),
        })
    }

    /// Builds a hermetic synthetic `A7RTOS`-like image in memory for tests that
    /// run without proprietary firmware blobs.
    pub fn from_synthetic(layout: A7RtosLayout, bytes: Vec<u8>) -> Self {
        assert_eq!(bytes.len(), layout.image_size as usize);
        let sha256 = sha256_hex(&bytes);
        Self {
            model: None,
            layout,
            sha256,
            bytes: Arc::from(bytes),
        }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn slice_va(&self, va: u32, len: usize) -> Option<&[u8]> {
        let off = va.checked_sub(self.layout.base_va)? as usize;
        let end = off.checked_add(len)?;
        self.bytes.get(off..end)
    }

    /// Verifies byte-for-byte AF/Lens parity between stock GR III `v2.21` and
    /// GR IIIx `v1.71` across all AF/Lens `.text` (`0x533e0000..0x536b0000`)
    /// and `.rodata` (`0x53c10000..0x53d60000`), and enumerates every differing
    /// byte across the entire 17,557,824-byte `A7RTOS` image (26 header/version
    /// bytes only).
    pub fn verify_gr3_gr3x_parity(
        gr3: &Self,
        gr3x: &Self,
    ) -> Result<Gr3ParityReport, FirmwareError> {
        for range in [GR3_UNIFIED_AF_TEXT_RANGE, GR3_UNIFIED_AF_RODATA_RANGE] {
            let a = gr3
                .slice_va(range.start, range.len() as usize)
                .expect("GR3 AF range in bounds");
            let b = gr3x
                .slice_va(range.start, range.len() as usize)
                .expect("GR3x AF range in bounds");
            for (idx, (&ga, &gb)) in a.iter().zip(b.iter()).enumerate() {
                if ga != gb {
                    return Err(FirmwareError::ParityMismatch {
                        va: range.start + idx as u32,
                        gr3_byte: ga,
                        gr3x_byte: gb,
                    });
                }
            }
        }

        let af_text = gr3
            .slice_va(
                GR3_UNIFIED_AF_TEXT_RANGE.start,
                GR3_UNIFIED_AF_TEXT_RANGE.len() as usize,
            )
            .expect("AF text slice");
        let af_text_sha256 = sha256_hex(af_text);
        let af_rodata = gr3
            .slice_va(
                GR3_UNIFIED_AF_RODATA_RANGE.start,
                GR3_UNIFIED_AF_RODATA_RANGE.len() as usize,
            )
            .expect("AF rodata slice");
        let af_rodata_sha256 = sha256_hex(af_rodata);

        let differing_vas: Vec<u32> = gr3
            .bytes()
            .iter()
            .zip(gr3x.bytes().iter())
            .enumerate()
            .filter_map(|(i, (&a, &b))| (a != b).then_some(gr3.layout.base_va + i as u32))
            .collect();

        Ok(Gr3ParityReport {
            total_rtos_bytes: gr3.bytes().len(),
            total_differing_bytes: differing_vas.len(),
            af_text_range: GR3_UNIFIED_AF_TEXT_RANGE,
            af_text_sha256,
            af_rodata_range: GR3_UNIFIED_AF_RODATA_RANGE,
            af_rodata_sha256,
            differing_vas,
        })
    }
}

/// Returns `Some(PathBuf)` if `GR_FW_DIR` is set to a non-empty path.
pub fn firmware_dir_from_env() -> Option<PathBuf> {
    std::env::var_os(GR_FW_DIR_ENV)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Lowercase 64-char hex SHA-256 helper shared across loader and patch overlay.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Rounds `val` down to a multiple of [`PAGE_SIZE`].
pub const fn page_align_down(val: u32) -> u32 {
    val & !(PAGE_SIZE - 1)
}

/// Rounds `val` up to a multiple of [`PAGE_SIZE`].
pub const fn page_align_up(val: u32) -> u32 {
    let mask = PAGE_SIZE - 1;
    (val + mask) & !mask
}
