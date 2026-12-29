//! Data-driven Fujifilm X half (`X-HF1` / `KC36D10`) firmware compatibility registry and
//! constant-RAM streaming firmware identifier.
//!
//! `x.5` tags releases by supported Fujifilm firmware version (`v<fuji_version>-x.5.<rev>`, starting
//! from `v2.0.0-x.5.1` for official `Ver.2.00` / internal `2.00.06`). When a user drops an
//! `FPUPDATE.DAT` in the browser PWA or CLI, [`identify_firmware`] / [`FirmwareIdentifier`] matches
//! its exact SHA-256 and byte length against [`FirmwareRegistry`] and classifies it into:
//! - [`FirmwareMatch::Supported`] — exact known stock firmware mapped to its latest compatible
//!   `x5_release_tag` and verified patch profiles;
//! - [`FirmwareMatch::UnsupportedVersion`] — genuine-looking Fujifilm X half `SUNP BURN FILE` whose
//!   SHA-256 is not in this build's registry, with best-effort `FFSD_BRN:KC36D10 v%X.0x%X.0x%X`
//!   version extraction so the web app can offer a 1-click `"firmware-support"` issue request (zero
//!   firmware bytes uploaded);
//! - [`FirmwareMatch::NotXHalfFirmware`] — wrong container magic, empty/truncated download, or a
//!   `SUNP BURN FILE` targeting a different camera project.
//!
//! Note: [`identify_firmware`] is an ergonomic pre-check and release-matching layer; pre-flight
//! gate `G1` ([`super::firmware::verify_stock_fpupdate`]) still independently enforces all 11
//! region SHA-256 digests, headers, `sum_u32 == 0`, and stock patch opcodes before any patch or
//! install action.

use std::io::Read;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::constants::{
    hex_encode_32, BRN_HEADER_SIZE, BRN_MAGIC, FFSD_BRN_PREFIX, FPUPDATE_SIZE,
    SHA256_STOCK_FPUPDATE_HEX, STOCK_FUJI_DISPLAY_VERSION, STOCK_FUJI_INTERNAL_VERSION,
    STOCK_FUJI_VERSION, X5_FUJI_PROJECT_ID, X5_RELEASE_TAG_V200,
};
use super::error::{Result, X5Error};
use super::firmware::BuiltinPatchId;

/// Maximum trailing signature/footer allowance beyond header `brn_size` when recognizing unknown
/// future X half `FPUPDATE.DAT` containers (`Ver.2.00` uses `0x500 = 1,280` B; allow up to `64` KiB).
const MAX_UNKNOWN_SIGNATURE_TRAILER_BYTES: u64 = 0x0001_0000;

const HEADER_BYTES: usize = BRN_HEADER_SIZE as usize;

/// Maximum `FFSD_BRN:` banner length examined in the sliding stream window
/// (`"FFSD_BRN:KC36D10 v2.0x00.0x06@HW_KC36D10_B0"` is `43` B).
const MAX_FFSD_BANNER_BYTES: usize = 64;

/// One verified Fujifilm X half (`X-HF1`) stock firmware entry in [`FirmwareRegistry`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FirmwareSupportEntry {
    /// Normalized 3-part Fujifilm firmware version (e.g. `"2.0.0"`), matching `x5_release_tag`.
    pub fuji_version: String,
    /// Fujifilm camera OSD / support-page version string (e.g. `"2.00"`).
    pub fuji_display_version: String,
    /// Internal `FFSD_BRN:KC36D10` version triple (e.g. `"2.00.06"` from `v2.0x00.0x06`).
    pub fuji_internal_version: String,
    /// Latest matching `x.5` release tag for this firmware (`"v<fuji_version>-x.5.<rev>"`, e.g. `"v2.0.0-x.5.1"`).
    pub x5_release_tag: String,
    /// Exact expected `FPUPDATE.DAT` byte length (e.g. `165_795_434`).
    pub size_bytes: u64,
    /// Exact lowercase 64-hex-char SHA-256 of the stock signed `FPUPDATE.DAT`.
    pub stock_sha256: String,
    /// Verified built-in patch profiles supported for this firmware image.
    pub supported_profiles: Vec<BuiltinPatchId>,
}

impl FirmwareSupportEntry {
    /// Official Fujifilm X half (`FINEPIX X-HF1`) `Ver.2.00` (`2.0.0` / internal `2.00.06`) entry.
    pub fn x_hf1_v2_0_0() -> Self {
        Self {
            fuji_version: STOCK_FUJI_VERSION.to_string(),
            fuji_display_version: STOCK_FUJI_DISPLAY_VERSION.to_string(),
            fuji_internal_version: STOCK_FUJI_INTERNAL_VERSION.to_string(),
            x5_release_tag: X5_RELEASE_TAG_V200.to_string(),
            size_bytes: FPUPDATE_SIZE,
            stock_sha256: SHA256_STOCK_FPUPDATE_HEX.to_string(),
            supported_profiles: vec![BuiltinPatchId::V1, BuiltinPatchId::P1, BuiltinPatchId::P2],
        }
    }

    /// Return the numeric `x.5` revision (`<rev>` in `v<fuji_version>-x.5.<rev>`).
    pub fn x5_revision(&self) -> Option<u32> {
        parse_x5_release_tag(&self.x5_release_tag)
            .filter(|(fw, _)| *fw == self.fuji_version)
            .map(|(_, rev)| rev)
    }

    /// Validate structural invariants on a registry row.
    pub fn validate(&self) -> Result<()> {
        if !is_valid_semver_triple(&self.fuji_version) {
            return Err(X5Error::FirmwareHeaderInvalid(format!(
                "invalid registry fuji_version {:?} (expected '<maj>.<min>.<patch>')",
                self.fuji_version
            )));
        }
        if !is_valid_fw_version_token(&self.fuji_display_version) {
            return Err(X5Error::FirmwareHeaderInvalid(format!(
                "invalid registry fuji_display_version {:?}",
                self.fuji_display_version
            )));
        }
        if !is_valid_fw_version_token(&self.fuji_internal_version) {
            return Err(X5Error::FirmwareHeaderInvalid(format!(
                "invalid registry fuji_internal_version {:?}",
                self.fuji_internal_version
            )));
        }
        let Some((tag_fw, _rev)) = parse_x5_release_tag(&self.x5_release_tag) else {
            return Err(X5Error::FirmwareHeaderInvalid(format!(
                "invalid registry x5_release_tag {:?} (expected 'v<fuji_version>-x.5.<rev>')",
                self.x5_release_tag
            )));
        };
        if tag_fw != self.fuji_version {
            return Err(X5Error::FirmwareHeaderInvalid(format!(
                "registry x5_release_tag {:?} does not match fuji_version {:?}",
                self.x5_release_tag, self.fuji_version
            )));
        }
        if self.size_bytes < HEADER_BYTES as u64 {
            return Err(X5Error::FirmwareHeaderInvalid(format!(
                "invalid registry size_bytes {} (< {HEADER_BYTES})",
                self.size_bytes
            )));
        }
        if !is_lowercase_sha256_hex(&self.stock_sha256) {
            return Err(X5Error::FirmwareHeaderInvalid(format!(
                "invalid registry stock_sha256 {:?} (expected 64 lowercase hex chars)",
                self.stock_sha256
            )));
        }
        if self.supported_profiles.is_empty() {
            return Err(X5Error::FirmwareHeaderInvalid(format!(
                "registry entry {} must declare at least one supported patch profile",
                self.x5_release_tag
            )));
        }
        Ok(())
    }
}

/// Structured classification returned by [`identify_firmware`], [`identify_firmware_bytes`], and
/// [`FirmwareIdentifier::finish`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum FirmwareMatch {
    /// Exact SHA-256 and byte-size match against a supported Fujifilm X half firmware release.
    Supported(FirmwareSupportEntry),
    /// Recognized Fujifilm X half `SUNP BURN FILE` container whose SHA-256 is not supported by
    /// this `x.5` release (for example an older `1.x` build or a newly released `2.x`/`3.x` update).
    UnsupportedVersion {
        /// Best-effort public SemVer version (e.g. `"2.1.0"`) extracted from `FFSD_BRN:KC36D10`.
        detected_version: Option<String>,
        /// Best-effort internal `FFSD_BRN:KC36D10` version triple (e.g. `"2.10.00"`).
        detected_internal_version: Option<String>,
        /// Lowercase 64-hex-char SHA-256 digest of the dropped firmware file.
        sha256: String,
        /// Total byte length of the dropped firmware file.
        size_bytes: u64,
    },
    /// File is not a valid Fujifilm X half `FPUPDATE.DAT` (wrong format, truncated, or other camera).
    NotXHalfFirmware {
        /// Non-PII human-readable explanation (never contains file paths or raw untrusted bytes).
        reason: String,
    },
}

impl FirmwareMatch {
    /// Returns the matched [`FirmwareSupportEntry`] if and only if supported.
    pub const fn supported_entry(&self) -> Option<&FirmwareSupportEntry> {
        match self {
            Self::Supported(entry) => Some(entry),
            Self::UnsupportedVersion { .. } | Self::NotXHalfFirmware { .. } => None,
        }
    }

    /// Returns `true` if this image is an exact supported stock firmware in the registry.
    pub const fn is_supported(&self) -> bool {
        matches!(self, Self::Supported(_))
    }
}

/// Data-driven catalog of supported Fujifilm X half (`X-HF1`) stock firmware images and their
/// matching `v<fuji_version>-x.5.<rev>` release tags.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FirmwareRegistry {
    entries: Vec<FirmwareSupportEntry>,
}

impl Default for FirmwareRegistry {
    fn default() -> Self {
        Self::builtin()
    }
}

impl FirmwareRegistry {
    /// Built-in authoritative registry shipped with `x5-core` (starting from Fujifilm `2.0.0` ->
    /// `v2.0.0-x.5.1`).
    pub fn builtin() -> Self {
        Self {
            entries: vec![FirmwareSupportEntry::x_hf1_v2_0_0()],
        }
    }

    /// Construct a validated registry from an explicit list of [`FirmwareSupportEntry`] rows.
    ///
    /// Rejects empty registries, malformed version/tag/hash fields, and duplicate `stock_sha256`
    /// digests.
    pub fn with_entries(entries: Vec<FirmwareSupportEntry>) -> Result<Self> {
        if entries.is_empty() {
            return Err(X5Error::FirmwareHeaderInvalid(
                "firmware registry must contain at least one entry".to_string(),
            ));
        }
        for (idx, entry) in entries.iter().enumerate() {
            entry.validate()?;
            if entries[..idx]
                .iter()
                .any(|prev| prev.stock_sha256 == entry.stock_sha256)
            {
                return Err(X5Error::FirmwareHeaderInvalid(format!(
                    "duplicate stock_sha256 in firmware registry: {}",
                    entry.stock_sha256
                )));
            }
        }
        Ok(Self { entries })
    }

    /// All supported firmware entries in this registry.
    pub fn entries(&self) -> &[FirmwareSupportEntry] {
        &self.entries
    }

    /// Look up a supported stock firmware by exact SHA-256 hex digest (case-insensitive 64-hex).
    pub fn lookup_sha256(&self, sha256_hex: &str) -> Option<&FirmwareSupportEntry> {
        if sha256_hex.len() != 64 || !sha256_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        self.entries
            .iter()
            .find(|e| e.stock_sha256.eq_ignore_ascii_case(sha256_hex))
    }

    /// Return the latest (`max <rev>` in `v<fuji_version>-x.5.<rev>`) entry for a Fujifilm version
    /// such as `"2.0.0"` (also accepts a leading `"v"`).
    pub fn latest_for_fuji_version(&self, fuji_version: &str) -> Option<&FirmwareSupportEntry> {
        let normalized = fuji_version.strip_prefix('v').unwrap_or(fuji_version);
        self.entries
            .iter()
            .filter(|e| e.fuji_version == normalized)
            .max_by_key(|e| e.x5_revision().unwrap_or(0))
    }

    /// Create a constant-RAM chunk-streaming identifier (ideal for browser `File.stream()` / WASM).
    pub fn identify_streaming(&self) -> FirmwareIdentifier<'_> {
        FirmwareIdentifier::new(self)
    }

    /// Identify an in-memory byte slice against this registry.
    pub fn identify_bytes(&self, bytes: &[u8]) -> FirmwareMatch {
        let mut id = self.identify_streaming();
        id.update(bytes);
        id.finish()
    }

    /// Stream-identify any [`Read`] source against this registry using a fixed 64 KiB stack/heap
    /// buffer (constant RAM regardless of file size).
    pub fn identify_reader<R: Read>(&self, mut reader: R) -> Result<FirmwareMatch> {
        let mut id = self.identify_streaming();
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            id.update(&buf[..n]);
        }
        Ok(id.finish())
    }
}

/// Parsed `FFSD_BRN:<project> v%X.0x%X.0x%X[@<hw>]` firmware banner.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedFfsdBanner {
    /// Sanitized ASCII project identifier (e.g. `"KC36D10"`).
    pub project: String,
    /// Public Fujifilm version derived from `(ulNewVer, ulNewSubVer)` (e.g. `"2.0.0"` for `v2.0x00.0x06`,
    /// `"2.1.0"` for `v2.0x10.0x00`, `"2.0.1"` for `v2.0x01.0x00`).
    pub fuji_version: String,
    /// Camera OSD display version (`"%X.%02X"`, e.g. `"2.00"`, `"2.10"`).
    pub fuji_display_version: String,
    /// Internal 3-component version (`"%X.%02X.%02X"`, e.g. `"2.00.06"`).
    pub fuji_internal_version: String,
}

impl ParsedFfsdBanner {
    /// Returns `true` when `project` targets Fujifilm X half (`KC36D10`).
    pub fn is_x_half(&self) -> bool {
        self.project == X5_FUJI_PROJECT_ID
    }
}

/// Constant-RAM, chunk-size-invariant firmware identifier for WASM and CLI pre-flight matching.
pub struct FirmwareIdentifier<'a> {
    registry: &'a FirmwareRegistry,
    hasher: Sha256,
    size_bytes: u64,
    header: [u8; HEADER_BYTES],
    header_filled: usize,
    /// Trailing window from previous chunk so `FFSD_BRN:...` banners split across arbitrary chunk
    /// boundaries (even 1-byte chunks) are always reconstructed intact.
    tail: [u8; FFSD_BRN_PREFIX.len() + MAX_FFSD_BANNER_BYTES],
    tail_len: usize,
    /// Active banner capture once `FFSD_BRN:` has been spotted (in case the remainder arrives in
    /// subsequent chunks).
    capturing: Option<Vec<u8>>,
    banner: Option<ParsedFfsdBanner>,
    foreign_project: Option<String>,
}

impl<'a> FirmwareIdentifier<'a> {
    pub fn new(registry: &'a FirmwareRegistry) -> Self {
        Self {
            registry,
            hasher: Sha256::new(),
            size_bytes: 0,
            header: [0u8; HEADER_BYTES],
            header_filled: 0,
            tail: [0u8; FFSD_BRN_PREFIX.len() + MAX_FFSD_BANNER_BYTES],
            tail_len: 0,
            capturing: None,
            banner: None,
            foreign_project: None,
        }
    }

    /// Feed the next slice of firmware bytes. Safe at any chunk size (`0..=usize::MAX`).
    pub fn update(&mut self, chunk: &[u8]) {
        if chunk.is_empty() {
            return;
        }
        self.hasher.update(chunk);
        self.size_bytes = self.size_bytes.saturating_add(chunk.len() as u64);

        if self.header_filled < HEADER_BYTES {
            let need = HEADER_BYTES - self.header_filled;
            let take = need.min(chunk.len());
            self.header[self.header_filled..self.header_filled + take]
                .copy_from_slice(&chunk[..take]);
            self.header_filled += take;
        }

        // Only scan for `FFSD_BRN:` if this file begins with `SUNP BURN FILE\0\0` and we haven't
        // already captured the primary `X-HF1` banner.
        let magic_check_len = self.header_filled.min(BRN_MAGIC.len());
        if self.header[..magic_check_len] != BRN_MAGIC[..magic_check_len] {
            return;
        }
        if self.banner.is_some() {
            return;
        }

        // Complete any in-flight `FFSD_BRN:` banner that started near the end of the previous chunk.
        let mut scan_from = 0usize;
        if let Some(mut cap) = self.capturing.take() {
            let rem = MAX_FFSD_BANNER_BYTES.saturating_sub(cap.len());
            let take = rem.min(chunk.len());
            match chunk[..take].iter().position(|&b| b == 0) {
                Some(end) => {
                    cap.extend_from_slice(&chunk[..end]);
                    if !cap.is_empty() {
                        self.record_banner_candidate(&cap);
                    }
                    scan_from = end + 1;
                    self.tail_len = 0;
                }
                None => {
                    cap.extend_from_slice(&chunk[..take]);
                    if cap.len() >= MAX_FFSD_BANNER_BYTES {
                        self.record_banner_candidate(&cap);
                        scan_from = take;
                        self.tail_len = 0;
                    } else {
                        self.capturing = Some(cap);
                        return;
                    }
                }
            }
            if self.banner.is_some() {
                return;
            }
        }
        let rest_chunk = &chunk[scan_from..];
        if rest_chunk.is_empty() {
            return;
        }

        // Scan boundary region (`tail` + leading bytes of `rest_chunk`) and then `rest_chunk`.
        let pfx_len = FFSD_BRN_PREFIX.len();
        if self.tail_len > 0 {
            let mut stitch = [0u8; (FFSD_BRN_PREFIX.len() * 2) + MAX_FFSD_BANNER_BYTES];
            stitch[..self.tail_len].copy_from_slice(&self.tail[..self.tail_len]);
            let head_take = (pfx_len - 1 + MAX_FFSD_BANNER_BYTES).min(rest_chunk.len());
            stitch[self.tail_len..self.tail_len + head_take]
                .copy_from_slice(&rest_chunk[..head_take]);
            let stitch_total = self.tail_len + head_take;
            let first_start = self.tail_len.saturating_sub(pfx_len - 1);
            for start in first_start..self.tail_len {
                if start + pfx_len > self.tail_len
                    && start + pfx_len <= stitch_total
                    && &stitch[start..start + pfx_len] == FFSD_BRN_PREFIX
                {
                    let after = &stitch[start + pfx_len..stitch_total];
                    self.consume_after_prefix(after);
                    if self.banner.is_some() || self.capturing.is_some() {
                        self.tail_len = 0;
                        return;
                    }
                }
            }
        }

        // Fast scan within `rest_chunk` for `FFSD_BRN:`.
        let mut idx = 0usize;
        while idx + pfx_len <= rest_chunk.len() {
            let Some(rel) = rest_chunk[idx..].iter().position(|&b| b == b'F') else {
                break;
            };
            let pos = idx + rel;
            if pos + pfx_len > rest_chunk.len() {
                break;
            }
            if &rest_chunk[pos..pos + pfx_len] == FFSD_BRN_PREFIX {
                let after = &rest_chunk[pos + pfx_len..];
                self.consume_after_prefix(after);
                if self.banner.is_some() || self.capturing.is_some() {
                    self.tail_len = 0;
                    return;
                }
                idx = pos + pfx_len;
            } else {
                idx = pos + 1;
            }
        }

        self.save_tail(rest_chunk);
    }

    fn consume_after_prefix(&mut self, after: &[u8]) {
        if after.first() == Some(&0) {
            // Standalone `"FFSD_BRN:\0"` literal inside updater rodata — skip.
            return;
        }
        let max_take = after.len().min(MAX_FFSD_BANNER_BYTES);
        if let Some(end) = after[..max_take].iter().position(|&b| b == 0) {
            self.record_banner_candidate(&after[..end]);
        } else if max_take == MAX_FFSD_BANNER_BYTES {
            self.record_banner_candidate(&after[..max_take]);
        } else {
            self.capturing = Some(after[..max_take].to_vec());
        }
    }

    fn record_banner_candidate(&mut self, body: &[u8]) {
        if let Some(parsed) = parse_ffsd_brn_body(body) {
            if parsed.is_x_half() {
                self.banner = Some(parsed);
            } else if self.foreign_project.is_none() {
                self.foreign_project = Some(parsed.project);
            }
        } else if self.foreign_project.is_none() {
            if let Some(proj) = extract_foreign_project_token(body) {
                if proj != X5_FUJI_PROJECT_ID {
                    self.foreign_project = Some(proj);
                }
            }
        }
    }

    fn save_tail(&mut self, chunk: &[u8]) {
        let max_keep = FFSD_BRN_PREFIX.len() - 1;
        if chunk.len() >= max_keep {
            self.tail[..max_keep].copy_from_slice(&chunk[chunk.len() - max_keep..]);
            self.tail_len = max_keep;
        } else {
            let total = self.tail_len + chunk.len();
            if total > max_keep {
                let drop_n = total - max_keep;
                self.tail.copy_within(drop_n..self.tail_len, 0);
                self.tail_len -= drop_n;
            }
            self.tail[self.tail_len..self.tail_len + chunk.len()].copy_from_slice(chunk);
            self.tail_len += chunk.len();
        }
    }

    /// Finalize SHA-256 and classify the streamed firmware image against [`FirmwareRegistry`].
    pub fn finish(mut self) -> FirmwareMatch {
        if let Some(cap) = self.capturing.take() {
            if self.banner.is_none() {
                self.record_banner_candidate(&cap);
            }
        }

        if self.size_bytes == 0 {
            return FirmwareMatch::NotXHalfFirmware {
                reason: "file is empty (0 bytes)".to_string(),
            };
        }

        let digest: [u8; 32] = self.hasher.finalize().into();
        let sha256 = hex_encode_32(&digest);

        // 1. Exact SHA-256 + byte-length match against a verified entry in the registry.
        if let Some(entry) = self.registry.lookup_sha256(&sha256) {
            if entry.size_bytes == self.size_bytes {
                return FirmwareMatch::Supported(entry.clone());
            }
        }

        // 2. Structural check for Fujifilm X half (`X-HF1`) `SUNP BURN FILE` container.
        if self.header_filled < HEADER_BYTES {
            return FirmwareMatch::NotXHalfFirmware {
                reason: format!(
                    "file is too small ({} bytes; need at least {HEADER_BYTES} bytes for a SUNP BURN FILE header)",
                    self.size_bytes
                ),
            };
        }
        if self.header[..BRN_MAGIC.len()] != BRN_MAGIC {
            return FirmwareMatch::NotXHalfFirmware {
                reason:
                    "missing 'SUNP BURN FILE' header (not a Fujifilm X half X-HF1 FPUPDATE.DAT)"
                        .to_string(),
            };
        }

        let declared_brn_size = u32::from_le_bytes([
            self.header[0x10],
            self.header[0x11],
            self.header[0x12],
            self.header[0x13],
        ]) as u64;
        if declared_brn_size < HEADER_BYTES as u64 {
            return FirmwareMatch::NotXHalfFirmware {
                reason: format!(
                    "invalid SUNP BURN FILE header: declared payload size {declared_brn_size} bytes is below {HEADER_BYTES}"
                ),
            };
        }
        if self.size_bytes < declared_brn_size {
            return FirmwareMatch::NotXHalfFirmware {
                reason: format!(
                    "truncated SUNP BURN FILE: got {} bytes, header requires at least {declared_brn_size} bytes (incomplete download)",
                    self.size_bytes
                ),
            };
        }
        if self.size_bytes > declared_brn_size.saturating_add(MAX_UNKNOWN_SIGNATURE_TRAILER_BYTES) {
            return FirmwareMatch::NotXHalfFirmware {
                reason: format!(
                    "unexpected trailing data past SUNP BURN FILE payload: file is {} bytes vs declared {declared_brn_size} bytes",
                    self.size_bytes
                ),
            };
        }

        // 3. Reject `SUNP BURN FILE` images belonging to a different Sunplus/iCatch camera project.
        if self.banner.is_none() {
            if let Some(other) = self.foreign_project {
                return FirmwareMatch::NotXHalfFirmware {
                    reason: format!(
                        "SUNP BURN FILE targets camera project '{other}', not Fujifilm X half ({X5_FUJI_PROJECT_ID})"
                    ),
                };
            }
        }

        // 4. Genuine-looking Fujifilm X half firmware of an unsupported/unrecognized version.
        let (detected_version, detected_internal_version) = match self.banner {
            Some(b) => (Some(b.fuji_version), Some(b.fuji_internal_version)),
            None => (None, None),
        };
        FirmwareMatch::UnsupportedVersion {
            detected_version,
            detected_internal_version,
            sha256,
            size_bytes: self.size_bytes,
        }
    }
}

/// Stream-identify an `FPUPDATE.DAT` reader against [`FirmwareRegistry::builtin`] in O(1) RAM.
pub fn identify_firmware<R: Read>(reader: R) -> Result<FirmwareMatch> {
    FirmwareRegistry::builtin().identify_reader(reader)
}

/// Identify an in-memory `FPUPDATE.DAT` byte slice against [`FirmwareRegistry::builtin`].
pub fn identify_firmware_bytes(bytes: &[u8]) -> FirmwareMatch {
    FirmwareRegistry::builtin().identify_bytes(bytes)
}

/// Parse a canonical `x.5` firmware-aligned release tag of the form `v<maj>.<min>.<patch>-x.5.<rev>`
/// (with `<rev> >= 1`, no leading zeros), returning `(<fuji_version>, <rev>)`.
///
/// Example: `parse_x5_release_tag("v2.0.0-x.5.1") == Some(("2.0.0", 1))`.
pub fn parse_x5_release_tag(tag: &str) -> Option<(&str, u32)> {
    let rest = tag.strip_prefix('v')?;
    let (fuji_ver, rev_str) = rest.split_once("-x.5.")?;
    if !is_valid_semver_triple(fuji_ver) {
        return None;
    }
    if rev_str.is_empty()
        || rev_str.len() > 6
        || rev_str.starts_with('0')
        || !rev_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let rev = rev_str.parse::<u32>().ok()?;
    (rev >= 1).then_some((fuji_ver, rev))
}

/// Parse an embedded `FFSD_BRN:<project> v%X.0x%X.0x%X[@<hw>]` banner (matching the firmware's own
/// parser strings at `fw+0x09bc4da9`: `"KC36D10"` + `"v%X.0x%X.0x%X"` and Setup OSD `"%X.%02X"`).
pub fn parse_ffsd_brn_banner(banner: &[u8]) -> Option<ParsedFfsdBanner> {
    let body = banner.strip_prefix(FFSD_BRN_PREFIX)?;
    let trimmed = match body.iter().position(|&b| b == 0) {
        Some(n) => &body[..n],
        None => body,
    };
    parse_ffsd_brn_body(trimmed)
}

fn parse_ffsd_brn_body(body: &[u8]) -> Option<ParsedFfsdBanner> {
    let text = core::str::from_utf8(body).ok()?;
    let (project, rest) = text.split_once(' ')?;
    if project.is_empty()
        || project.len() > 16
        || !project
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return None;
    }
    let ver_part = rest
        .split(['@', ' ', '\r', '\n', '\t'])
        .next()
        .unwrap_or("");
    let v_rest = ver_part.strip_prefix('v')?;
    let mut segs = v_rest.split('.');
    let maj_hex = segs.next()?;
    let sub_hex = segs.next()?.strip_prefix("0x")?;
    let rev_hex = segs.next()?.strip_prefix("0x")?;
    if segs.next().is_some() {
        return None;
    }
    let maj = parse_bounded_hex_u8(maj_hex)?;
    let sub = parse_bounded_hex_u8(sub_hex)?;
    let rev = parse_bounded_hex_u8(rev_hex)?;

    let fuji_display_version = format!("{maj:X}.{sub:02X}");
    let fuji_internal_version = format!("{maj:X}.{sub:02X}.{rev:02X}");
    // Fujifilm OSD displays `%X.%02X` (BCD-in-hex: `v2.0x00` -> `2.00` -> SemVer `2.0.0`,
    // `v2.0x10` -> `2.10` -> `2.1.0`, `v2.0x01` -> `2.01` -> `2.0.1`). If non-BCD hex nibbles
    // (`A..F`) ever occur, fall back to clean `"{maj:X}.{sub:02X}"`.
    let fuji_version = match (bcd_u8(maj), bcd_nibbles(sub)) {
        (Some(m), Some((hi, lo))) => format!("{m}.{hi}.{lo}"),
        _ => fuji_display_version.clone(),
    };

    Some(ParsedFfsdBanner {
        project: project.to_string(),
        fuji_version,
        fuji_display_version,
        fuji_internal_version,
    })
}

fn extract_foreign_project_token(body: &[u8]) -> Option<String> {
    // Only recognize `"<PROJECT> v..."` with strictly safe ASCII identifier characters so random
    // binary noise or malicious bytes can never appear in `NotXHalfFirmware::reason`.
    let space = body.iter().position(|&b| b == b' ')?;
    if !(3..=16).contains(&space) || body.get(space + 1) != Some(&b'v') {
        return None;
    }
    let proj = &body[..space];
    if !proj
        .iter()
        .all(|&b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
    {
        return None;
    }
    core::str::from_utf8(proj).ok().map(str::to_string)
}

fn parse_bounded_hex_u8(s: &str) -> Option<u8> {
    if s.is_empty() || s.len() > 2 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u8::from_str_radix(s, 16).ok()
}

const fn bcd_nibbles(v: u8) -> Option<(u8, u8)> {
    let hi = (v >> 4) & 0x0F;
    let lo = v & 0x0F;
    if hi <= 9 && lo <= 9 {
        Some((hi, lo))
    } else {
        None
    }
}

const fn bcd_u8(v: u8) -> Option<u8> {
    match bcd_nibbles(v) {
        Some((hi, lo)) => Some(hi * 10 + lo),
        None => None,
    }
}

fn is_valid_semver_triple(s: &str) -> bool {
    let mut parts = s.split('.');
    let ok_part = |p: &str| {
        !p.is_empty()
            && p.len() <= 3
            && p.bytes().all(|b| b.is_ascii_digit())
            && (p.len() == 1 || !p.starts_with('0'))
    };
    matches!(
        (parts.next(), parts.next(), parts.next(), parts.next()),
        (Some(a), Some(b), Some(c), None) if ok_part(a) && ok_part(b) && ok_part(c)
    )
}

pub(crate) fn is_valid_fw_version_token(s: &str) -> bool {
    if s.is_empty() || s.len() > 16 {
        return false;
    }
    let mut seg_count = 0usize;
    for seg in s.split('.') {
        if seg.is_empty() || seg.len() > 3 || !seg.bytes().all(|b| b.is_ascii_hexdigit()) {
            return false;
        }
        seg_count += 1;
    }
    matches!(seg_count, 2 | 3)
}

pub(crate) fn is_lowercase_sha256_hex(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
