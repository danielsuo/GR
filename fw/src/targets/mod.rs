//! Isolated per-vendor camera & lens firmware target modules and unified
//! fail-closed inspection and capability-gating dispatch.
//!
//! - [`ricoh_gr`] — Ricoh GR III (`ricoh-gr-iii`), GR IIIx (`ricoh-gr-iiix`), and
//!   GR IV (`ricoh-gr-iv`): pinned container verification, 8-partition safety
//!   fence, verified stock backup, reversible SD Stage A trial packs, in-RAM
//!   patch dry-runs, and `A7RTOS` AF/lens extractors.
//! - [`ricoh_gr4_cfw`] — Isolated Ricoh GR IV (`KB636`, `v1.21`) deterministic
//!   silicon-`RELC`-safe Type-2 LZSS repacker, SquashFS 4.0 LZ4 `INITFS`
//!   overlay engine, `I1`–`I6` / `G1`–`G8` safety auditor, and fail-closed
//!   `C:\GR\ENABLE.CFG` opt-in kill-switch (`CFW_FLASH_STAGE_ENABLED = false`;
//!   does not touch [`ricoh_gr`] or the shared zero-flash dispatcher).
//! - [`panasonic_lumix`] — Panasonic Lumix DMC-GM1 (`panasonic-gm1`), DMC-GM5
//!   (`panasonic-gm5`), and H-FS12032 12-32mm MEGA O.I.S. (`panasonic-h-fs12032`):
//!   read-only byte-verified inspection of `UPD\0` + `panasonic\0` `.bin` body
//!   containers (IEEE CRC-32, encryption/hash mode, section directory, ECDSA
//!   P-256 status; zero decryption keys embedded) and `PL` `.lin` MFT lens
//!   containers (32-B header + 32-B mirrored trailer, `sum_all_u32_le == 0`),
//!   plus structural/SHA-256/entropy fallback for unrecognized-magic payloads
//!   (trial staging and flash writes always fail closed).
//! - [`fujifilm_x`] — Fujifilm X100VI (`fujifilm-x100vi`), X-T30 III
//!   (`fujifilm-x-t30-iii`), XF 23mm f/2 (`fujifilm-xf23f2`), and XC 15-45mm OIS
//!   PZ (`fujifilm-xc15-45`): tether/simulation + read-only byte-verified
//!   inspection of `type=4/6/8` body `.DAT` containers (`b ^ 0xFF` transform,
//!   one's-complement checksums, Method-4 LZ77 framing, `type=8` strict ASN.1
//!   DER ECDSA P-256 signature trailer status, and `>= 7.90 b/B` high-entropy
//!   accounting; zero keys embedded, zero unpacking) and `type=4/5` raw
//!   plaintext XF/XC lens `.DAT` containers, plus structural/SHA-256/entropy
//!   fallback for unrecognized-header payloads (trial staging fails closed).
//! - [`fujifilm_xhalf`] — Fujifilm X half (`fujifilm-x-half`, `X-HF1` /
//!   `KC36D10`, `x.5`): distinct Sunplus/iCatch `SPCA6500` `SUNP BURN FILE`
//!   (`.DAT`/`.brn`) target. Read-only inspection in the shared dispatcher
//!   (`SupportTier::IsolatedGatedPatcher`, `flash_write_allowed = false`);
//!   mandatory-backup `G1`–`G8`-gated `v2.0.0-x.5.1` `DRAM CODE`-only patcher,
//!   SD stager/recovery, and offline `raw2dng` DNG 1.4 converter isolated to
//!   [`fujifilm_xhalf`], `cli/fujifilm-x-half`, and `wasm/fujifilm-x-half`
//!   (`web/fujifilm-x-half/`).

#[cfg(feature = "std")]
#[path = "fujifilm-x/mod.rs"]
pub mod fujifilm_x;
#[cfg(feature = "std")]
#[path = "fujifilm-x-half/mod.rs"]
pub mod fujifilm_xhalf;
#[cfg(feature = "std")]
#[path = "panasonic-lumix/mod.rs"]
pub mod panasonic_lumix;
#[path = "ricoh-gr/mod.rs"]
pub mod ricoh_gr;
#[cfg(feature = "std")]
#[path = "ricoh-gr-iv/mod.rs"]
pub mod ricoh_gr4_cfw;

#[cfg(feature = "std")]
mod dispatch {
    use super::{fujifilm_x, fujifilm_xhalf, panasonic_lumix, ricoh_gr};
    use crate::catalog::{
        resolve_camera_target, CameraTargetDescriptor, CameraTargetId, CapabilitySet,
        FlashSafetyPolicy, SupportTier, TargetCapability, TargetKind, VendorId,
        FUJIFILM_FLASH_SAFETY_POLICY,
    };
    use crate::error::InstallerError;
    use crate::zip::{extract_zip_entry, list_zip_entries, looks_like_zip, validate_rel_path};
    use serde::{Deserialize, Serialize};

    /// Minimum byte count required for read-only header/structure inspection.
    pub const MIN_INSPECT_BYTES: usize = 16;
    /// Fixed window size (bytes) used for Shannon entropy and regime layout scans.
    pub const ENTROPY_WINDOW_BYTES: usize = 4096;
    /// Leading byte window scanned for raw printable ASCII tokens.
    pub const HEADER_ASCII_SCAN_BYTES: usize = 256;
    /// Minimum printable ASCII run length emitted in `header_ascii_preview`.
    const MIN_HEADER_ASCII_RUN: usize = 4;
    /// Maximum printable ASCII token length emitted in `header_ascii_preview`.
    const MAX_HEADER_ASCII_TOKEN_LEN: usize = 64;
    /// Maximum number of leading ASCII preview tokens reported.
    pub const MAX_HEADER_ASCII_TOKENS: usize = 8;
    /// Maximum number of contiguous entropy-regime sections emitted inline.
    pub const MAX_LAYOUT_SECTIONS: usize = 32;
    /// Window entropy threshold (bits/byte) classified as compressed/encrypted-like.
    const HIGH_ENTROPY_THRESHOLD: f64 = 7.5;
    /// Window entropy threshold (bits/byte) classified as sparse/low-entropy.
    const LOW_ENTROPY_THRESHOLD: f64 = 1.0;

    /// High-level verification/inspection outcome across all vendors.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum InspectionStatus {
        /// Passed full pinned SHA-256, checksum, and partition verification on a
        /// [`SupportTier::ContainerVerifyAndRamTrial`] target.
        VerifiedPinnedRelease,
        /// Container format was cleanly recognized, but this version or sibling
        /// variant is not pinned for verification or SD trial staging.
        UnverifiedContainerRecognized,
        /// Byte-verified container header/trailer and non-cryptographic integrity
        /// check (e.g. Panasonic `UPD\0` IEEE CRC-32, `PL` `.lin`
        /// `sum_all_u32_le == 0`, or Fujifilm `.DAT` one's-complement segment
        /// checksums) passed strictly in read-only mode. No decryption keys are
        /// embedded, no digital signature is cryptographically verified, and
        /// trial staging / flash writes remain blocked.
        ReadOnlyContainerChecksumVerified,
        /// Safe, format-agnostic read-only byte/SHA-256/entropy/safety report
        /// (no proprietary container field offsets assumed).
        ReadOnlyStructuralInspection,
    }

    /// Byte-distribution regime of a contiguous fixed-window span.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum SectionRegime {
        ZeroPadding,
        OnesPadding,
        LowEntropy,
        Structured,
        HighEntropy,
    }

    /// Contiguous fixed-window regime span inside an inspected firmware payload.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct StructuralSection {
        pub offset_bytes: usize,
        pub len_bytes: usize,
        pub regime: SectionRegime,
        pub mean_entropy_bits_per_byte: f64,
    }

    /// Raw printable ASCII run observed within the first [`HEADER_ASCII_SCAN_BYTES`]
    /// bytes. Reported strictly as a byte-level preview, never as an assumed field.
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    pub struct HeaderAsciiToken {
        pub offset_bytes: usize,
        pub text: String,
    }

    /// Overall and fixed-window Shannon entropy summary (bits/byte in `0.0..=8.0`).
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct EntropySummary {
        pub overall_bits_per_byte: f64,
        pub window_size_bytes: usize,
        pub window_count: usize,
        pub min_window_bits_per_byte: f64,
        pub max_window_bits_per_byte: f64,
        pub mean_window_bits_per_byte: f64,
        pub high_entropy_windows: usize,
        pub low_entropy_windows: usize,
    }

    /// Verified, format-agnostic structural report computed directly from raw bytes.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct StructuralSummary {
        pub size_bytes: usize,
        pub sha256: String,
        pub leading_16_hex: String,
        pub aligned_4: bool,
        pub aligned_16: bool,
        pub aligned_512: bool,
        pub aligned_4096: bool,
        pub zero_byte_count: usize,
        pub ff_byte_count: usize,
        pub nonzero_ratio: f64,
        pub distinct_byte_values: usize,
        pub header_ascii_preview: Vec<HeaderAsciiToken>,
        pub entropy: EntropySummary,
        pub sections: Vec<StructuralSection>,
        pub sections_truncated: bool,
    }

    /// Owned, JSON-roundtrippable snapshot of the target's active support tier
    /// and non-bypassable zero-flash [`FlashSafetyPolicy`].
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    pub struct SafetyTierSummary {
        pub support_tier: SupportTier,
        pub capabilities: CapabilitySet,
        pub flash_write_allowed: bool,
        pub persistent_nvram_write_allowed: bool,
        pub trial_staging_allowed: bool,
        pub power_cycle_restores_stock: bool,
        pub updater_filename_blocked_from_sd_root: bool,
        pub blocked_updater_globs: Vec<String>,
        pub blocked_device_nodes: Vec<String>,
        pub blocked_service_modes: Vec<String>,
        pub fenced_partitions: Vec<String>,
        pub fence_all_partitions: bool,
        pub power_cycle_invariant: String,
    }

    impl SafetyTierSummary {
        pub(crate) fn from_policy(
            support_tier: SupportTier,
            capabilities: CapabilitySet,
            policy: &FlashSafetyPolicy,
            updater_filename_blocked_from_sd_root: bool,
        ) -> Self {
            Self {
                support_tier,
                capabilities,
                flash_write_allowed: policy.flash_write_allowed,
                persistent_nvram_write_allowed: policy.persistent_nvram_write_allowed,
                trial_staging_allowed: support_tier.allows_trial_staging()
                    && capabilities.sd_ram_trial_pack,
                power_cycle_restores_stock: policy.power_cycle_restores_stock,
                updater_filename_blocked_from_sd_root,
                blocked_updater_globs: policy
                    .blocked_updater_globs
                    .iter()
                    .map(|&s| s.to_owned())
                    .collect(),
                blocked_device_nodes: policy
                    .blocked_device_nodes
                    .iter()
                    .map(|&s| s.to_owned())
                    .collect(),
                blocked_service_modes: policy
                    .blocked_service_modes
                    .iter()
                    .map(|&s| s.to_owned())
                    .collect(),
                fenced_partitions: policy
                    .fenced_partitions
                    .iter()
                    .map(|&s| s.to_owned())
                    .collect(),
                fence_all_partitions: policy.fence_all_partitions,
                power_cycle_invariant: policy.power_cycle_invariant.to_owned(),
            }
        }
    }

    /// Per-vendor detail block embedded in [`MultiCameraInspection`].
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "vendor_format", rename_all = "snake_case")]
    pub enum VendorInspectionDetail {
        RicohGr {
            inspection: Box<ricoh_gr::FirmwareInspection>,
        },
        PanasonicLumix(panasonic_lumix::PanasonicPackageSummary),
        FujifilmX(fujifilm_x::FujifilmPackageSummary),
        FujifilmXhalf(Box<fujifilm_xhalf::FujifilmXhalfPackageSummary>),
    }

    /// Unified read-only firmware inspection report across all registered camera
    /// and interchangeable-lens vendors.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct MultiCameraInspection {
        pub vendor: VendorId,
        pub target_id: Option<CameraTargetId>,
        pub target_slug: Option<String>,
        pub display_name: String,
        pub target_kind: Option<TargetKind>,
        pub file_name: Option<String>,
        pub archive_sha256: Option<String>,
        pub archive_entry_name: Option<String>,
        pub format_classification: String,
        pub analysis_provenance: String,
        pub status: InspectionStatus,
        pub structure: StructuralSummary,
        pub safety: SafetyTierSummary,
        pub detail: VendorInspectionDetail,
    }

    pub(crate) struct InspectionPayload<'a> {
        pub outer_file_name: Option<&'a str>,
        pub archive_sha256: Option<String>,
        pub archive_entry_name: Option<String>,
        pub bytes: &'a [u8],
    }

    impl<'a> InspectionPayload<'a> {
        pub fn effective_name(&self) -> Option<&str> {
            self.archive_entry_name
                .as_deref()
                .and_then(|p| p.rsplit('/').next())
                .or(self.outer_file_name)
        }
    }

    /// Resolves a canonical or legacy target slug, returning a typed
    /// [`InstallerError::UnknownTarget`] when unregistered.
    pub fn resolve_target_or_err(
        slug_or_alias: &str,
    ) -> Result<&'static CameraTargetDescriptor, InstallerError> {
        resolve_camera_target(slug_or_alias)
            .ok_or_else(|| InstallerError::UnknownTarget(slug_or_alias.trim().to_owned()))
    }

    /// Enforces that `target` supports `capability` under its [`SupportTier`]
    /// and non-bypassable [`FlashSafetyPolicy`], failing closed with
    /// [`InstallerError::UnsupportedForTarget`] otherwise.
    pub fn ensure_target_capability(
        target: &CameraTargetDescriptor,
        capability: TargetCapability,
    ) -> Result<(), InstallerError> {
        if matches!(capability, TargetCapability::FlashWrite)
            || target.safety_policy.flash_write_allowed
            || !target.supports(capability)
        {
            return Err(InstallerError::UnsupportedForTarget {
                target: target.id,
                tier: target.support_tier,
                capability,
            });
        }
        if matches!(
            capability,
            TargetCapability::ContainerVerify
                | TargetCapability::StockBackupArchive
                | TargetCapability::SdRamTrialPack
                | TargetCapability::InRamPatchDryRun
        ) && !target.support_tier.allows_trial_staging()
        {
            return Err(InstallerError::UnsupportedForTarget {
                target: target.id,
                tier: target.support_tier,
                capability,
            });
        }
        Ok(())
    }

    /// Validates a candidate relative SD staging path against both POSIX path
    /// safety and `target_id`'s non-bypassable [`FlashSafetyPolicy`] (blocking
    /// device nodes, flash utilities, and root-level firmware updater files).
    pub fn validate_target_sd_staging_path(
        target_id: CameraTargetId,
        rel_path: &str,
    ) -> Result<(), InstallerError> {
        validate_rel_path(rel_path)?;
        let target = target_id.descriptor();
        let policy = &target.safety_policy;
        if policy.is_blocked_device_path(rel_path) {
            return Err(InstallerError::SafetyPolicyBlocked {
                target: target_id,
                reason: format!("blocked flash device or utility path `{rel_path}`"),
            });
        }
        let is_root_file = !rel_path.contains('/');
        if (is_root_file || !target.support_tier.allows_trial_staging())
            && policy.matches_updater_filename(rel_path)
        {
            return Err(InstallerError::SafetyPolicyBlocked {
                target: target_id,
                reason: format!(
                    "firmware updater filename `{rel_path}` is blocked from SD staging by {} zero-flash policy",
                    target.vendor.display_name()
                ),
            });
        }
        Ok(())
    }

    /// Builds a reversible SD trial pack gated by `target_id`'s [`SupportTier`].
    ///
    /// Fails closed with [`InstallerError::UnsupportedForTarget`] on every
    /// [`SupportTier::ContainerInspectReadOnly`] and
    /// [`SupportTier::TetherAndSimOnly`] target (all Panasonic Lumix and
    /// Fujifilm X bodies and lenses), and delegates to
    /// [`ricoh_gr::build_stage_a_pack`] for verified Ricoh GR targets.
    pub fn stage_trial_pack_for_target(
        target_id: CameraTargetId,
        req: &ricoh_gr::StageARequest<'_>,
    ) -> Result<ricoh_gr::StageAPack, InstallerError> {
        let target = target_id.descriptor();
        ensure_target_capability(target, TargetCapability::SdRamTrialPack)?;
        let Some(expected_model) = target.ricoh_model else {
            return Err(InstallerError::UnsupportedForTarget {
                target: target.id,
                tier: target.support_tier,
                capability: TargetCapability::SdRamTrialPack,
            });
        };
        if req.report.model != expected_model {
            return Err(InstallerError::ModelMismatch {
                expected: expected_model,
                detected: req.report.model,
                detected_version: req.report.version.clone(),
            });
        }
        let pack = ricoh_gr::build_stage_a_pack(req)?;
        for file in &pack.expected_files {
            validate_target_sd_staging_path(target_id, &file.rel_path)?;
        }
        Ok(pack)
    }

    /// Gates a capability (such as [`TargetCapability::SdRamTrialPack`],
    /// [`TargetCapability::StockBackupArchive`], or
    /// [`TargetCapability::InRamPatchDryRun`]) against an optional `--target`
    /// selector or auto-detected non-Ricoh filename, returning the resolved
    /// Ricoh [`ricoh_gr::CameraModel`] when permitted.
    pub fn gate_target_capability_for_input(
        target_hint: Option<&str>,
        file_name: Option<&str>,
        bytes: &[u8],
        capability: TargetCapability,
    ) -> Result<Option<ricoh_gr::CameraModel>, InstallerError> {
        if let Some(raw_target) = target_hint.map(str::trim).filter(|s| !s.is_empty()) {
            let target = resolve_target_or_err(raw_target)?;
            ensure_target_capability(target, capability)?;
            return Ok(target.ricoh_model);
        }
        let clean_name = validate_optional_basename(file_name)?;
        if looks_like_zip(bytes) {
            if let Ok(entries) = list_zip_entries(bytes) {
                let is_backup = entries
                    .iter()
                    .any(|e| e.name == ricoh_gr::BACKUP_MANIFEST_FILENAME);
                if !is_backup {
                    for entry in entries.iter().filter(|e| !e.is_dir) {
                        let base = entry.name.rsplit('/').next().unwrap_or(&entry.name);
                        if ricoh_gr::is_root_firmware_filename(base) {
                            return Ok(None);
                        }
                        if let Some(id) = infer_non_ricoh_gate_target(base) {
                            ensure_target_capability(id.descriptor(), capability)?;
                        }
                    }
                }
            }
            return Ok(None);
        }
        if !ricoh_gr::looks_like_ricoh_payload(clean_name, bytes) {
            if let Some(id) = fujifilm_xhalf::infer_xhalf_gate_target_from_bytes(bytes)
                .or_else(|| fujifilm_x::infer_fujifilm_gate_target_from_bytes(bytes))
                .or_else(|| clean_name.and_then(infer_non_ricoh_gate_target))
                .or_else(|| panasonic_lumix::infer_panasonic_gate_target_from_bytes(bytes))
            {
                ensure_target_capability(id.descriptor(), capability)?;
            }
        }
        Ok(None)
    }

    fn infer_non_ricoh_gate_target(base: &str) -> Option<CameraTargetId> {
        if let Some(id) = fujifilm_x::infer_fujifilm_target_from_filename(base)
            .or_else(|| panasonic_lumix::infer_panasonic_target_from_filename(base))
        {
            return Some(id);
        }
        if matches!(
            panasonic_lumix::PanasonicPackageKind::from_filename(base),
            Some(panasonic_lumix::PanasonicPackageKind::LensFirmwareLin)
        ) {
            return Some(CameraTargetId::PanasonicHFs12032);
        }
        match fujifilm_x::FujifilmPackageKind::from_filename(base) {
            Some(fujifilm_x::FujifilmPackageKind::BodyFpUpdateDat) => {
                Some(CameraTargetId::FujifilmX100vi)
            }
            Some(
                fujifilm_x::FujifilmPackageKind::XfLensDat
                | fujifilm_x::FujifilmPackageKind::XMountLensDat
                | fujifilm_x::FujifilmPackageKind::GfLensDat,
            ) => Some(CameraTargetId::FujifilmXf23f2),
            Some(fujifilm_x::FujifilmPackageKind::XcLensDat) => {
                Some(CameraTargetId::FujifilmXc1545)
            }
            _ => None,
        }
    }

    /// Safe, read-only firmware inspection across all registered vendors
    /// (Ricoh GR, Panasonic Lumix `.bin`/`.lin`, and Fujifilm X `.DAT`, plus
    /// single-firmware `.zip` archives).
    ///
    /// Performs zero disk writes, zero flash operations, and zero unverified
    /// proprietary header-offset guesses. Rejects empty, truncated, oversized,
    /// path-traversal, and cross-vendor-mismatched inputs fail-closed.
    pub fn inspect_firmware_bytes(
        target_hint: Option<&str>,
        file_name: Option<&str>,
        bytes: &[u8],
    ) -> Result<MultiCameraInspection, InstallerError> {
        let clean_name = validate_optional_basename(file_name)?;
        if bytes.len() < MIN_INSPECT_BYTES {
            return Err(InstallerError::Truncated {
                expected: MIN_INSPECT_BYTES,
                actual: bytes.len(),
            });
        }
        if bytes.len() > ricoh_gr::MAX_UNPACKED_LEN {
            return Err(InstallerError::SizeMismatch {
                component: "firmware input",
                expected: ricoh_gr::MAX_UNPACKED_LEN,
                actual: bytes.len(),
            });
        }

        let explicit_target = match target_hint.map(str::trim).filter(|s| !s.is_empty()) {
            Some(slug) => {
                let t = resolve_target_or_err(slug)?;
                ensure_target_capability(t, TargetCapability::ContainerInspect)?;
                Some(t)
            }
            None => None,
        };

        // Explicit Ricoh target delegates straight to the Ricoh verifier/inspector.
        if let Some(target) = explicit_target {
            if target.vendor == VendorId::Ricoh {
                return ricoh_gr::inspect_for_catalog(Some(target), clean_name, bytes);
            }
            return inspect_non_ricoh_with_target(target, clean_name, bytes);
        }

        // Auto-detect vendor when no target hint is provided.
        if looks_like_zip(bytes) {
            let Some((entry_name, entry_bytes)) =
                extract_single_zip_payload(bytes, &[".bin", ".lin", ".dat"])?
            else {
                return Err(InstallerError::ZipInvalid(
                    "ZIP archive does not contain a supported .bin, .lin, or .dat firmware entry"
                        .to_owned(),
                ));
            };
            let entry_base = entry_name.rsplit('/').next().unwrap_or(&entry_name);
            if ricoh_gr::looks_like_ricoh_payload(Some(entry_base), &entry_bytes) {
                return ricoh_gr::inspect_for_catalog(None, clean_name, bytes);
            }
            if entry_bytes.len() < MIN_INSPECT_BYTES {
                return Err(InstallerError::Truncated {
                    expected: MIN_INSPECT_BYTES,
                    actual: entry_bytes.len(),
                });
            }
            let vendor = detect_non_ricoh_vendor(Some(entry_base), &entry_bytes)?;
            let payload = InspectionPayload {
                outer_file_name: clean_name,
                archive_sha256: Some(ricoh_gr::sha256_hex(bytes)),
                archive_entry_name: Some(entry_name),
                bytes: &entry_bytes,
            };
            return match vendor {
                VendorId::Panasonic => panasonic_lumix::inspect_firmware(None, payload),
                VendorId::Fujifilm => dispatch_fujifilm_inspection(None, payload),
                VendorId::Ricoh => ricoh_gr::inspect_for_catalog(None, clean_name, bytes),
            };
        }

        if ricoh_gr::looks_like_ricoh_payload(clean_name, bytes) {
            return ricoh_gr::inspect_for_catalog(None, clean_name, bytes);
        }

        let vendor = detect_non_ricoh_vendor(clean_name, bytes)?;
        let max_len = max_container_len_for_input(vendor, None, bytes);
        if bytes.len() > max_len {
            return Err(InstallerError::SizeMismatch {
                component: "firmware container",
                expected: max_len,
                actual: bytes.len(),
            });
        }
        let payload = InspectionPayload {
            outer_file_name: clean_name,
            archive_sha256: None,
            archive_entry_name: None,
            bytes,
        };
        match vendor {
            VendorId::Panasonic => panasonic_lumix::inspect_firmware(None, payload),
            VendorId::Fujifilm => dispatch_fujifilm_inspection(None, payload),
            VendorId::Ricoh => ricoh_gr::inspect_for_catalog(None, clean_name, bytes),
        }
    }

    const _: () = assert!(fujifilm_x::MAX_FUJIFILM_DAT_LEN <= ricoh_gr::MAX_UNPACKED_LEN);
    const _: () = assert!(fujifilm_xhalf::MAX_XHALF_DAT_LEN <= ricoh_gr::MAX_UNPACKED_LEN);
    const _: () = assert!(ricoh_gr::MAX_RICOH_UNPACKED_LEN <= ricoh_gr::MAX_UNPACKED_LEN);

    fn max_container_len_for_input(
        vendor: VendorId,
        explicit_target: Option<&CameraTargetDescriptor>,
        bytes: &[u8],
    ) -> usize {
        match vendor {
            VendorId::Fujifilm => match explicit_target.map(|t| t.id) {
                Some(CameraTargetId::FujifilmXhalf) => fujifilm_xhalf::MAX_XHALF_DAT_LEN,
                Some(_) => fujifilm_x::MAX_FUJIFILM_DAT_LEN,
                None if fujifilm_xhalf::has_xhalf_brn_magic(bytes) => {
                    fujifilm_xhalf::MAX_XHALF_DAT_LEN
                }
                None => fujifilm_x::MAX_FUJIFILM_DAT_LEN,
            },
            VendorId::Panasonic | VendorId::Ricoh => ricoh_gr::MAX_PACKED_LEN,
        }
    }

    fn dispatch_fujifilm_inspection(
        explicit_target: Option<&'static CameraTargetDescriptor>,
        payload: InspectionPayload<'_>,
    ) -> Result<MultiCameraInspection, InstallerError> {
        let is_xhalf_magic = fujifilm_xhalf::has_xhalf_brn_magic(payload.bytes);
        if matches!(
            explicit_target.map(|t| t.id),
            Some(CameraTargetId::FujifilmXhalf)
        ) || is_xhalf_magic
        {
            return fujifilm_xhalf::inspect_firmware(explicit_target, payload);
        }
        if payload.bytes.len() > fujifilm_x::MAX_FUJIFILM_DAT_LEN {
            return Err(InstallerError::SizeMismatch {
                component: "firmware container",
                expected: fujifilm_x::MAX_FUJIFILM_DAT_LEN,
                actual: payload.bytes.len(),
            });
        }
        fujifilm_x::inspect_firmware(explicit_target, payload)
    }

    fn inspect_non_ricoh_with_target(
        target: &'static CameraTargetDescriptor,
        clean_name: Option<&str>,
        bytes: &[u8],
    ) -> Result<MultiCameraInspection, InstallerError> {
        let max_len = max_container_len_for_input(target.vendor, Some(target), bytes);
        if bytes.len() > max_len {
            return Err(InstallerError::SizeMismatch {
                component: "firmware container",
                expected: max_len,
                actual: bytes.len(),
            });
        }
        if looks_like_zip(bytes) {
            let allowed_exts: &[&str] = match target.vendor {
                VendorId::Panasonic => &[".bin", ".lin"],
                VendorId::Fujifilm => &[".dat"],
                VendorId::Ricoh => &[".bin"],
            };
            let Some((entry_name, entry_bytes)) = extract_single_zip_payload(bytes, allowed_exts)?
            else {
                return Err(InstallerError::TargetMismatch {
                    target: target.id,
                    reason: format!(
                        "ZIP archive contains no {} entry for `{}`",
                        allowed_exts.join("/"),
                        target.slug
                    ),
                });
            };
            if entry_bytes.len() < MIN_INSPECT_BYTES {
                return Err(InstallerError::Truncated {
                    expected: MIN_INSPECT_BYTES,
                    actual: entry_bytes.len(),
                });
            }
            let entry_base = entry_name.rsplit('/').next().unwrap_or(&entry_name);
            reject_ricoh_cross_vendor(target, Some(entry_base), &entry_bytes)?;
            let payload = InspectionPayload {
                outer_file_name: clean_name,
                archive_sha256: Some(ricoh_gr::sha256_hex(bytes)),
                archive_entry_name: Some(entry_name),
                bytes: &entry_bytes,
            };
            return match target.vendor {
                VendorId::Panasonic => panasonic_lumix::inspect_firmware(Some(target), payload),
                VendorId::Fujifilm => dispatch_fujifilm_inspection(Some(target), payload),
                VendorId::Ricoh => ricoh_gr::inspect_for_catalog(Some(target), clean_name, bytes),
            };
        }

        reject_ricoh_cross_vendor(target, clean_name, bytes)?;
        let payload = InspectionPayload {
            outer_file_name: clean_name,
            archive_sha256: None,
            archive_entry_name: None,
            bytes,
        };
        match target.vendor {
            VendorId::Panasonic => panasonic_lumix::inspect_firmware(Some(target), payload),
            VendorId::Fujifilm => dispatch_fujifilm_inspection(Some(target), payload),
            VendorId::Ricoh => ricoh_gr::inspect_for_catalog(Some(target), clean_name, bytes),
        }
    }

    fn reject_ricoh_cross_vendor(
        target: &CameraTargetDescriptor,
        file_name: Option<&str>,
        bytes: &[u8],
    ) -> Result<(), InstallerError> {
        if ricoh_gr::has_ricoh_firmware_magic(bytes) {
            return Err(InstallerError::TargetMismatch {
                target: target.id,
                reason: format!(
                    "input carries Ricoh GR firmware header magic, not a {} package",
                    target.vendor.display_name()
                ),
            });
        }
        if let Some(name) = file_name {
            if ricoh_gr::is_root_firmware_filename(name) {
                return Err(InstallerError::TargetMismatch {
                    target: target.id,
                    reason: format!(
                        "filename `{name}` matches Ricoh `fwdc*.bin` updater naming, not `{}`",
                        target.slug
                    ),
                });
            }
        }
        Ok(())
    }

    fn detect_non_ricoh_vendor(
        file_name: Option<&str>,
        bytes: &[u8],
    ) -> Result<VendorId, InstallerError> {
        let Some(name) = file_name else {
            if panasonic_lumix::detect_package_kind_from_bytes(bytes).is_some() {
                return Ok(VendorId::Panasonic);
            }
            if fujifilm_xhalf::has_xhalf_brn_magic(bytes)
                || fujifilm_x::detect_package_kind_from_bytes(bytes).is_some()
            {
                return Ok(VendorId::Fujifilm);
            }
            return Err(InstallerError::UnknownTarget(
                "cannot auto-detect firmware vendor without a filename hint or `--target <slug>`"
                    .to_owned(),
            ));
        };
        let lower = name.to_ascii_lowercase();
        if FUJIFILM_FLASH_SAFETY_POLICY.matches_updater_filename(name) || lower.ends_with(".dat") {
            Ok(VendorId::Fujifilm)
        } else if lower.ends_with(".lin") || lower.ends_with(".bin") {
            Ok(VendorId::Panasonic)
        } else {
            Err(InstallerError::UnknownTarget(format!(
                "unrecognized firmware filename `{name}` (pass `--target <slug>` or supply a Ricoh `.zip`/`fwdc*.bin`, Panasonic `.bin`/`.lin`, or Fujifilm `.DAT`)"
            )))
        }
    }

    /// Validates that an optional filename hint is a single, traversal-free
    /// basename (`validate_rel_path` + no `/` directory separators).
    fn validate_optional_basename(file_name: Option<&str>) -> Result<Option<&str>, InstallerError> {
        let Some(raw) = file_name else {
            return Ok(None);
        };
        if raw.is_empty() {
            return Ok(None);
        }
        validate_rel_path(raw)?;
        if raw.contains('/') {
            return Err(InstallerError::SdPathInvalid(format!(
                "filename hint must be a basename without directory components: {raw}"
            )));
        }
        Ok(Some(raw))
    }

    pub(crate) fn extract_single_zip_payload(
        zip_bytes: &[u8],
        allowed_exts: &[&str],
    ) -> Result<Option<(String, Vec<u8>)>, InstallerError> {
        let entries = list_zip_entries(zip_bytes)?;
        let matching: Vec<_> = entries
            .iter()
            .filter(|entry| {
                if entry.is_dir {
                    return false;
                }
                let base = entry.name.rsplit('/').next().unwrap_or(&entry.name);
                if base.starts_with('.') || entry.name.starts_with("__MACOSX/") {
                    return false;
                }
                let lower = base.to_ascii_lowercase();
                allowed_exts.iter().any(|ext| lower.ends_with(ext))
            })
            .collect();
        match matching.as_slice() {
            [] => Ok(None),
            [single] => {
                let max_len = if single.name.to_ascii_lowercase().ends_with(".dat") {
                    fujifilm_xhalf::MAX_XHALF_DAT_LEN
                } else {
                    ricoh_gr::MAX_PACKED_LEN
                };
                if zip_bytes.len() > max_len {
                    return Err(InstallerError::SizeMismatch {
                        component: "firmware ZIP archive",
                        expected: max_len,
                        actual: zip_bytes.len(),
                    });
                }
                let data = extract_zip_entry(zip_bytes, single, max_len)?;
                Ok(Some((single.name.clone(), data)))
            }
            many => Err(InstallerError::ZipInvalid(format!(
                "ambiguous ZIP archive contains {} firmware entries ({}); inspect one file at a time",
                many.len(),
                allowed_exts.join("/")
            ))),
        }
    }

    /// Computes a deterministic, format-agnostic [`StructuralSummary`] directly
    /// from `bytes` (zero proprietary format assumptions).
    pub fn compute_structural_summary(bytes: &[u8]) -> StructuralSummary {
        let len = bytes.len();
        let sha256 = ricoh_gr::sha256_hex(bytes);
        let head_len = len.min(16);
        let leading_16_hex = hex::encode(&bytes[..head_len]);

        let mut total_hist = [0usize; 256];
        for &b in bytes {
            total_hist[usize::from(b)] += 1;
        }
        let zero_byte_count = total_hist[0x00];
        let ff_byte_count = total_hist[0xff];
        let distinct_byte_values = total_hist.iter().filter(|&&c| c > 0).count();
        let nonzero_ratio = if len == 0 {
            0.0
        } else {
            round4((len - zero_byte_count) as f64 / len as f64)
        };
        let overall_bits_per_byte = round4(shannon_entropy(&total_hist, len));

        let mut window_count = 0usize;
        let mut min_win = f64::INFINITY;
        let mut max_win = 0.0f64;
        let mut sum_win = 0.0f64;
        let mut high_entropy_windows = 0usize;
        let mut low_entropy_windows = 0usize;

        struct RunAccum {
            offset_bytes: usize,
            len_bytes: usize,
            regime: SectionRegime,
            weighted_entropy: f64,
        }
        let mut current_run: Option<RunAccum> = None;
        let mut sections: Vec<StructuralSection> = Vec::new();
        let mut sections_truncated = false;

        let push_run = |run: RunAccum, out: &mut Vec<StructuralSection>, truncated: &mut bool| {
            if out.len() < MAX_LAYOUT_SECTIONS {
                let mean = if run.len_bytes == 0 {
                    0.0
                } else {
                    round4(run.weighted_entropy / run.len_bytes as f64)
                };
                out.push(StructuralSection {
                    offset_bytes: run.offset_bytes,
                    len_bytes: run.len_bytes,
                    regime: run.regime,
                    mean_entropy_bits_per_byte: mean,
                });
            } else {
                *truncated = true;
            }
        };

        let mut offset = 0usize;
        for chunk in bytes.chunks(ENTROPY_WINDOW_BYTES) {
            let mut win_hist = [0usize; 256];
            for &b in chunk {
                win_hist[usize::from(b)] += 1;
            }
            let h = shannon_entropy(&win_hist, chunk.len());
            window_count += 1;
            if h < min_win {
                min_win = h;
            }
            if h > max_win {
                max_win = h;
            }
            sum_win += h;
            if h >= HIGH_ENTROPY_THRESHOLD {
                high_entropy_windows += 1;
            }
            if h <= LOW_ENTROPY_THRESHOLD {
                low_entropy_windows += 1;
            }

            let regime = if win_hist[0x00] == chunk.len() {
                SectionRegime::ZeroPadding
            } else if win_hist[0xff] == chunk.len() {
                SectionRegime::OnesPadding
            } else if h <= LOW_ENTROPY_THRESHOLD {
                SectionRegime::LowEntropy
            } else if h >= HIGH_ENTROPY_THRESHOLD {
                SectionRegime::HighEntropy
            } else {
                SectionRegime::Structured
            };

            match current_run.take() {
                Some(mut run) if run.regime == regime => {
                    run.len_bytes += chunk.len();
                    run.weighted_entropy += h * chunk.len() as f64;
                    current_run = Some(run);
                }
                Some(prev) => {
                    push_run(prev, &mut sections, &mut sections_truncated);
                    current_run = Some(RunAccum {
                        offset_bytes: offset,
                        len_bytes: chunk.len(),
                        regime,
                        weighted_entropy: h * chunk.len() as f64,
                    });
                }
                None => {
                    current_run = Some(RunAccum {
                        offset_bytes: offset,
                        len_bytes: chunk.len(),
                        regime,
                        weighted_entropy: h * chunk.len() as f64,
                    });
                }
            }
            offset += chunk.len();
        }
        if let Some(last) = current_run {
            push_run(last, &mut sections, &mut sections_truncated);
        }

        let (min_window_bits_per_byte, max_window_bits_per_byte, mean_window_bits_per_byte) =
            if window_count == 0 {
                (0.0, 0.0, 0.0)
            } else {
                (
                    round4(min_win),
                    round4(max_win),
                    round4(sum_win / window_count as f64),
                )
            };

        StructuralSummary {
            size_bytes: len,
            sha256,
            leading_16_hex,
            aligned_4: len.is_multiple_of(4),
            aligned_16: len.is_multiple_of(16),
            aligned_512: len.is_multiple_of(512),
            aligned_4096: len.is_multiple_of(4096),
            zero_byte_count,
            ff_byte_count,
            nonzero_ratio,
            distinct_byte_values,
            header_ascii_preview: extract_header_ascii_preview(bytes),
            entropy: EntropySummary {
                overall_bits_per_byte,
                window_size_bytes: ENTROPY_WINDOW_BYTES,
                window_count,
                min_window_bits_per_byte,
                max_window_bits_per_byte,
                mean_window_bits_per_byte,
                high_entropy_windows,
                low_entropy_windows,
            },
            sections,
            sections_truncated,
        }
    }

    pub(crate) fn shannon_entropy(hist: &[usize; 256], total: usize) -> f64 {
        if total == 0 {
            return 0.0;
        }
        let inv = 1.0 / (total as f64);
        let mut h = 0.0f64;
        for &count in hist {
            if count > 0 {
                let p = (count as f64) * inv;
                h -= p * p.log2();
            }
        }
        if h <= 0.0 {
            0.0
        } else {
            h.min(8.0)
        }
    }

    fn round4(v: f64) -> f64 {
        let r = (v * 10_000.0).round() / 10_000.0;
        if r == 0.0 {
            0.0
        } else {
            r
        }
    }

    fn extract_header_ascii_preview(bytes: &[u8]) -> Vec<HeaderAsciiToken> {
        let head = &bytes[..bytes.len().min(HEADER_ASCII_SCAN_BYTES)];
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < head.len() && out.len() < MAX_HEADER_ASCII_TOKENS {
            if is_printable_ascii(head[i]) {
                let start = i;
                while i < head.len() && is_printable_ascii(head[i]) {
                    i += 1;
                }
                let run = &head[start..i];
                if run.len() >= MIN_HEADER_ASCII_RUN {
                    let clipped = &run[..run.len().min(MAX_HEADER_ASCII_TOKEN_LEN)];
                    if let Ok(s) = core::str::from_utf8(clipped) {
                        let trimmed = s.trim();
                        if trimmed.len() >= MIN_HEADER_ASCII_RUN {
                            out.push(HeaderAsciiToken {
                                offset_bytes: start,
                                text: trimmed.to_owned(),
                            });
                        }
                    }
                }
            } else {
                i += 1;
            }
        }
        out
    }

    const fn is_printable_ascii(b: u8) -> bool {
        b >= 0x20 && b <= 0x7e
    }
}

#[cfg(feature = "std")]
pub use dispatch::{
    compute_structural_summary, ensure_target_capability, gate_target_capability_for_input,
    inspect_firmware_bytes, resolve_target_or_err, stage_trial_pack_for_target,
    validate_target_sd_staging_path, EntropySummary, HeaderAsciiToken, InspectionStatus,
    MultiCameraInspection, SafetyTierSummary, SectionRegime, StructuralSection, StructuralSummary,
    VendorInspectionDetail, ENTROPY_WINDOW_BYTES, HEADER_ASCII_SCAN_BYTES, MAX_HEADER_ASCII_TOKENS,
    MAX_LAYOUT_SECTIONS, MIN_INSPECT_BYTES,
};
#[cfg(feature = "std")]
pub(crate) use dispatch::{extract_single_zip_payload, shannon_entropy, InspectionPayload};
