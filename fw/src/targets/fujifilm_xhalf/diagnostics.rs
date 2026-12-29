//! Allowlist-only non-PII diagnostic snapshot serializer, Windows v1 detection helper, and
//! pre-filled GitHub Issue / `mailto:` URL builders (`SPEC.md` §8.3.2, §8.6).
//!
//! Every field of [`DiagnosticsSnapshot`] is either a closed enum, a boolean, or a validated
//! coarse release-version tag, making it structurally impossible to place photos, EXIF, serial
//! numbers, camera fingerprints, calibration hashes, file paths, usernames, or raw `User-Agent`
//! strings into diagnostic output or issue URLs.

use serde::{Deserialize, Serialize, Serializer};

use super::constants::{
    GITHUB_ISSUES_NEW_URL, MAX_GITHUB_ISSUE_URL_BYTES, MAX_MAILTO_URL_BYTES, X5_RELEASE_TAG_V200,
};
use super::error::{DiagnosticErrorCode, Result, X5Error};
use super::registry::{is_lowercase_sha256_hex, is_valid_fw_version_token, FirmwareMatch};

/// Pre-flight gate identifier (`G1`–`G8`, `SPEC.md` §5.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum GateId {
    G1,
    G2,
    G3,
    G4,
    G5,
    G6,
    G7,
    G8,
}

impl GateId {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::G1 => "G1",
            Self::G2 => "G2",
            Self::G3 => "G3",
            Self::G4 => "G4",
            Self::G5 => "G5",
            Self::G6 => "G6",
            Self::G7 => "G7",
            Self::G8 => "G8",
        }
    }
}

impl core::fmt::Display for GateId {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Binary verdict for a pre-flight gate (`pass | fail`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GateOutcome {
    Pass,
    Fail,
}

impl GateOutcome {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Fail => "fail",
        }
    }
}

/// Coarse allowlisted application release version (e.g. `"0.1.0"` or `"0.1.0+06d3e7c"`).
///
/// Rejects paths, emails, whitespace, query separators, and long hex digests (`> 12` hex chars
/// after `+`) so camera/file SHA-256 hashes can never be smuggled into `app_version`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppVersion(String);

impl AppVersion {
    pub const MAX_LEN: usize = 32;

    pub fn new(raw: impl Into<String>) -> Result<Self> {
        let s = raw.into();
        if s.is_empty() || s.len() > Self::MAX_LEN {
            return Err(X5Error::DiagnosticsInvalid(
                "app_version must be 1..=32 ASCII chars".to_string(),
            ));
        }
        let (ver_part, sha_part) = match s.split_once('+') {
            Some((v, sha)) => {
                if !(7..=12).contains(&sha.len())
                    || !sha
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                {
                    return Err(X5Error::DiagnosticsInvalid(
                        "app_version '+<sha>' suffix must be 7..=12 lowercase hex chars"
                            .to_string(),
                    ));
                }
                (v, Some(sha))
            }
            None => (s.as_str(), None),
        };
        let _ = sha_part;
        // Require leading ASCII digit (or `'v'` + ASCII digit for firmware-aligned release tags
        // such as `v2.0.0-x.5.1`) and forbid pure hex digests or path/identity separators.
        let ver_core = ver_part.strip_prefix('v').unwrap_or(ver_part);
        if ver_core.is_empty()
            || !ver_core.as_bytes()[0].is_ascii_digit()
            || !ver_core
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-')
            || !ver_core.contains('.')
        {
            return Err(X5Error::DiagnosticsInvalid(
                "app_version must be a release tag such as 'v2.0.0-x.5.1' or '0.1.0+abcdef0'"
                    .to_string(),
            ));
        }
        Ok(Self(s))
    }

    /// Current `x5-core` crate version (`CARGO_PKG_VERSION`).
    pub fn current() -> Self {
        Self(env!("CARGO_PKG_VERSION").to_string())
    }

    /// Current firmware-aligned `x.5` release tag (`"v2.0.0-x.5.1"`).
    pub fn current_release_tag() -> Self {
        Self(X5_RELEASE_TAG_V200.to_string())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Default for AppVersion {
    fn default() -> Self {
        Self::current()
    }
}

impl Serialize for AppVersion {
    fn serialize<S: Serializer>(&self, serializer: S) -> core::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.0)
    }
}

/// Coarse OS family allowlist (`SPEC.md` §8.6.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OsFamily {
    MacOs,
    Windows,
    Linux,
    ChromeOs,
    Android,
    Ios,
    Unknown,
}

/// Coarse OS family + optional major version (e.g. `macOS 15`, `Windows 11`, `Linux`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoarseOs {
    pub family: OsFamily,
    pub major: Option<u16>,
}

impl CoarseOs {
    pub const fn new(family: OsFamily, major: Option<u16>) -> Self {
        Self { family, major }
    }

    pub fn format_label(self) -> String {
        let base = match self.family {
            OsFamily::MacOs => "macOS",
            OsFamily::Windows => "Windows",
            OsFamily::Linux => "Linux",
            OsFamily::ChromeOs => "ChromeOS",
            OsFamily::Android => "Android",
            OsFamily::Ios => "iOS",
            OsFamily::Unknown => return "unknown".to_string(),
        };
        match self.major {
            Some(m) if m <= 999 => format!("{base} {m}"),
            _ => base.to_string(),
        }
    }
}

impl Serialize for CoarseOs {
    fn serialize<S: Serializer>(&self, serializer: S) -> core::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.format_label())
    }
}

/// Coarse CPU architecture allowlist (`arm64 | x86_64 | unknown`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CpuArch {
    Arm64,
    X86_64,
    #[default]
    Unknown,
}

impl CpuArch {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Arm64 => "arm64",
            Self::X86_64 => "x86_64",
            Self::Unknown => "unknown",
        }
    }
}

/// Coarse browser / client family allowlist (`SPEC.md` §8.6.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BrowserFamily {
    Chrome,
    Edge,
    Chromium,
    Safari,
    Firefox,
    Cli,
    Unknown,
}

/// Coarse browser family + optional major version (e.g. `Chrome 134`, `Safari 18`, `CLI`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoarseBrowser {
    pub family: BrowserFamily,
    pub major: Option<u16>,
}

impl CoarseBrowser {
    pub const fn new(family: BrowserFamily, major: Option<u16>) -> Self {
        Self { family, major }
    }

    pub fn format_label(self) -> String {
        let base = match self.family {
            BrowserFamily::Chrome => "Chrome",
            BrowserFamily::Edge => "Edge",
            BrowserFamily::Chromium => "Chromium",
            BrowserFamily::Safari => "Safari",
            BrowserFamily::Firefox => "Firefox",
            BrowserFamily::Cli => "CLI",
            BrowserFamily::Unknown => return "unknown".to_string(),
        };
        match self.major {
            Some(m) if m <= 999 => format!("{base} {m}"),
            _ => base.to_string(),
        }
    }
}

impl Serialize for CoarseBrowser {
    fn serialize<S: Serializer>(&self, serializer: S) -> core::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.format_label())
    }
}

/// Boolean-only browser/runtime capability flags (`SPEC.md` §8.6.3).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticCapabilities {
    pub secure_context: bool,
    pub webusb: bool,
    pub fsaa_dir_picker: bool,
    pub service_worker: bool,
    pub indexeddb: bool,
    pub wasm: bool,
    pub pwa_standalone: bool,
}

impl DiagnosticCapabilities {
    fn compact_summary(self) -> String {
        format!(
            "secure_context={},webusb={},fsaa_dir_picker={},service_worker={},indexeddb={},wasm={},pwa_standalone={}",
            self.secure_context,
            self.webusb,
            self.fsaa_dir_picker,
            self.service_worker,
            self.indexeddb,
            self.wasm,
            self.pwa_standalone
        )
    }
}

/// Allowlisted firmware verification state — never exposes raw file hashes (`SPEC.md` §8.6.3).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FirmwareDiagStatus {
    VerifiedVer200,
    UnsupportedVersion,
    NotXHalf,
    Mismatch,
    #[default]
    NotLoaded,
}

impl FirmwareDiagStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::VerifiedVer200 => "X-HF1 Ver.2.00 (verified)",
            Self::UnsupportedVersion => "unsupported_version",
            Self::NotXHalf => "not_xhalf",
            Self::Mismatch => "mismatch",
            Self::NotLoaded => "not_loaded",
        }
    }

    /// Map a [`FirmwareMatch`] result into the corresponding non-PII diagnostic status.
    pub const fn from_firmware_match(m: &FirmwareMatch) -> Self {
        match m {
            FirmwareMatch::Supported(_) => Self::VerifiedVer200,
            FirmwareMatch::UnsupportedVersion { .. } => Self::UnsupportedVersion,
            FirmwareMatch::NotXHalfFirmware { .. } => Self::NotXHalf,
        }
    }
}

impl Serialize for FirmwareDiagStatus {
    fn serialize<S: Serializer>(&self, serializer: S) -> core::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

/// Allowlisted active view identifier (`wizard_step_1..5 | converter | restore | recovery`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActiveView {
    #[serde(rename = "wizard_step_1")]
    WizardStep1,
    #[serde(rename = "wizard_step_2")]
    WizardStep2,
    #[serde(rename = "wizard_step_3")]
    WizardStep3,
    #[serde(rename = "wizard_step_4")]
    WizardStep4,
    #[serde(rename = "wizard_step_5")]
    WizardStep5,
    Converter,
    Restore,
    Recovery,
}

impl ActiveView {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WizardStep1 => "wizard_step_1",
            Self::WizardStep2 => "wizard_step_2",
            Self::WizardStep3 => "wizard_step_3",
            Self::WizardStep4 => "wizard_step_4",
            Self::WizardStep5 => "wizard_step_5",
            Self::Converter => "converter",
            Self::Restore => "restore",
            Self::Recovery => "recovery",
        }
    }
}

/// Allowlisted selected setup/recovery mode (`SPEC.md` §8.6.3).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SelectedMode {
    #[default]
    #[serde(rename = "none")]
    None,
    #[serde(rename = "tier0_a")]
    Tier0A,
    #[serde(rename = "tier0_b")]
    Tier0B,
    #[serde(rename = "tier1")]
    Tier1,
    #[serde(rename = "tier2_2b")]
    Tier2Path2b,
    #[serde(rename = "factory_restore")]
    FactoryRestore,
    #[serde(rename = "isp_recovery")]
    IspRecovery,
}

impl SelectedMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Tier0A => "tier0_a",
            Self::Tier0B => "tier0_b",
            Self::Tier1 => "tier1",
            Self::Tier2Path2b => "tier2_2b",
            Self::FactoryRestore => "factory_restore",
            Self::IspRecovery => "isp_recovery",
        }
    }
}

/// Allowlisted most-recent gate evaluation (`none` or `G1..G8` + `pass | fail`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LastGate {
    #[default]
    None,
    Evaluated {
        gate: GateId,
        outcome: GateOutcome,
    },
}

impl LastGate {
    pub fn format_label(self) -> String {
        match self {
            Self::None => "none".to_string(),
            Self::Evaluated { gate, outcome } => format!("{} {}", gate.as_str(), outcome.as_str()),
        }
    }
}

impl Serialize for LastGate {
    fn serialize<S: Serializer>(&self, serializer: S) -> core::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.format_label())
    }
}

/// Fixed-field, allowlist-only non-PII diagnostic snapshot (`SPEC.md` §8.6.3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DiagnosticsSnapshot {
    pub app_version: AppVersion,
    pub os: CoarseOs,
    pub arch: CpuArch,
    pub browser: CoarseBrowser,
    pub capabilities: DiagnosticCapabilities,
    pub fw_version: FirmwareDiagStatus,
    pub active_view: ActiveView,
    pub selected_mode: SelectedMode,
    pub last_gate: LastGate,
    pub last_error_code: DiagnosticErrorCode,
    pub lsc_cached: bool,
}

impl DiagnosticsSnapshot {
    /// Render the canonical plain-text allowlist block shown in the Feedback preview modal,
    /// copied by `"Copy Diagnostics"`, and URL-encoded into `diagnostics=` (`SPEC.md` §8.6.2–§8.6.4).
    pub fn to_text(&self) -> String {
        format!(
            "app_version: {}\nos: {}\narch: {}\nbrowser: {}\ncapabilities: {}\nfw_version: {}\nactive_view: {}\nselected_mode: {}\nlast_gate: {}\nlast_error_code: {}\nlsc_cached: {}",
            self.app_version.as_str(),
            self.os.format_label(),
            self.arch.as_str(),
            self.browser.format_label(),
            self.capabilities.compact_summary(),
            self.fw_version.as_str(),
            self.active_view.as_str(),
            self.selected_mode.as_str(),
            self.last_gate.format_label(),
            self.last_error_code.as_str(),
            self.lsc_cached,
        )
    }

    /// Serialize the exact 11 allowlisted fields as pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String> {
        serde_json::to_string_pretty(self)
            .map_err(|e| X5Error::DiagnosticsInvalid(format!("JSON serialization failed: {e}")))
    }
}

/// Issue-filing category mapped to `.github/ISSUE_TEMPLATE/*.yml` (`SPEC.md` §8.6.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum IssueCategory {
    WindowsSupport,
    FirmwareSupport,
    BugReport,
    GeneralFeedback,
}

impl IssueCategory {
    pub const fn slug(self) -> &'static str {
        match self {
            Self::WindowsSupport => "windows-support",
            Self::FirmwareSupport => "firmware-support",
            Self::BugReport => "bug-report",
            Self::GeneralFeedback => "general-feedback",
        }
    }

    pub fn from_slug(slug: &str) -> Option<Self> {
        match slug {
            "windows-support" => Some(Self::WindowsSupport),
            "firmware-support" => Some(Self::FirmwareSupport),
            "bug-report" => Some(Self::BugReport),
            "general-feedback" => Some(Self::GeneralFeedback),
            _ => None,
        }
    }

    pub const fn template(self) -> &'static str {
        match self {
            Self::WindowsSupport => "windows-support.yml",
            Self::FirmwareSupport => "firmware-support.yml",
            Self::BugReport => "bug-report.yml",
            Self::GeneralFeedback => "feedback.yml",
        }
    }

    pub const fn labels_csv(self) -> &'static str {
        match self {
            Self::WindowsSupport => "windows,enhancement",
            Self::FirmwareSupport => "firmware-support,enhancement",
            Self::BugReport => "bug,web",
            Self::GeneralFeedback => "feedback,web",
        }
    }

    pub const fn default_title(self) -> Option<&'static str> {
        match self {
            Self::WindowsSupport => Some("Request: Windows support"),
            Self::FirmwareSupport => Some("Request: Firmware version support"),
            Self::BugReport | Self::GeneralFeedback => None,
        }
    }

    pub const fn fallback_subject(self) -> &'static str {
        match self {
            Self::WindowsSupport => "x.5: Request Windows support",
            Self::FirmwareSupport => "x.5: Request firmware version support",
            Self::BugReport => "x.5: Bug / setup report",
            Self::GeneralFeedback => "x.5: Feedback",
        }
    }
}

/// Strictly validated metadata for a 1-click `"firmware-support"` issue request when a user drops
/// an unrecognized Fujifilm X half `FPUPDATE.DAT` (zero firmware bytes, zero file paths/PII).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FirmwareSupportReport {
    detected_version: Option<String>,
    detected_internal_version: Option<String>,
    sha256: String,
    size_bytes: u64,
}

impl FirmwareSupportReport {
    /// Validate and build a `"firmware-support"` report payload.
    pub fn new(
        detected_version: Option<String>,
        detected_internal_version: Option<String>,
        sha256: impl Into<String>,
        size_bytes: u64,
    ) -> Result<Self> {
        if let Some(ref v) = detected_version {
            if !is_valid_fw_version_token(v) {
                return Err(X5Error::DiagnosticsInvalid(format!(
                    "invalid detected_version token {v:?}"
                )));
            }
        }
        if let Some(ref iv) = detected_internal_version {
            if !is_valid_fw_version_token(iv) {
                return Err(X5Error::DiagnosticsInvalid(format!(
                    "invalid detected_internal_version token {iv:?}"
                )));
            }
        }
        let sha256 = sha256.into();
        if !is_lowercase_sha256_hex(&sha256) {
            return Err(X5Error::DiagnosticsInvalid(
                "firmware-support sha256 must be 64 lowercase ASCII hex chars".to_string(),
            ));
        }
        if size_bytes == 0 {
            return Err(X5Error::DiagnosticsInvalid(
                "firmware-support size_bytes must be > 0".to_string(),
            ));
        }
        Ok(Self {
            detected_version,
            detected_internal_version,
            sha256,
            size_bytes,
        })
    }

    /// Build a [`FirmwareSupportReport`] directly from a [`FirmwareMatch::UnsupportedVersion`].
    /// Returns `None` for already-supported or non-X-half files.
    pub fn from_match(m: &FirmwareMatch) -> Option<Self> {
        match m {
            FirmwareMatch::UnsupportedVersion {
                detected_version,
                detected_internal_version,
                sha256,
                size_bytes,
            } => Self::new(
                detected_version.clone(),
                detected_internal_version.clone(),
                sha256.clone(),
                *size_bytes,
            )
            .ok(),
            FirmwareMatch::Supported(_) | FirmwareMatch::NotXHalfFirmware { .. } => None,
        }
    }

    pub fn detected_version(&self) -> Option<&str> {
        self.detected_version.as_deref()
    }

    pub fn detected_internal_version(&self) -> Option<&str> {
        self.detected_internal_version.as_deref()
    }

    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    pub const fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    /// Issue title pre-filled into GitHub's `firmware-support.yml` issue form.
    pub fn issue_title(&self) -> String {
        match self.detected_version.as_deref() {
            Some(v) => format!("Request: Fujifilm X half firmware {v} support"),
            None => "Request: Fujifilm X half firmware support (unrecognized version)".to_string(),
        }
    }

    /// Canonical plain-text block containing only public firmware version, SHA-256, and byte size
    /// (never firmware bytes, file paths, or camera/user identifiers).
    pub fn to_text(&self) -> String {
        format!(
            "detected_fw_version: {}\ndetected_fw_internal_version: {}\nfw_sha256: {}\nfw_size_bytes: {}\nfw_bytes_uploaded: 0",
            self.detected_version.as_deref().unwrap_or("unknown"),
            self.detected_internal_version
                .as_deref()
                .unwrap_or("unknown"),
            self.sha256,
            self.size_bytes,
        )
    }
}

/// RFC 3986 percent-encoding (unreserved `A-Z a-z 0-9 - . _ ~` preserved; spaces encoded as `+`
/// when `plus_for_space` is true, `%20` otherwise). Output is guaranteed 100% ASCII.
fn url_encode_component(input: &str, plus_for_space: bool) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(input.len() + 32);
    for &b in input.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                out.push(b as char);
            }
            b' ' if plus_for_space => out.push('+'),
            _ => {
                out.push('%');
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0F) as usize] as char);
            }
        }
    }
    out
}

/// Build a pre-filled `https://github.com/libimg/camera/issues/new?...` URL hard-capped at
/// `<= 4,096` ASCII bytes (`SPEC.md` §8.6.2). Passing `snapshot = None` omits `diagnostics`
/// entirely (when the user unchecks *"Include non-personal setup diagnostics"*).
pub fn build_github_issue_url(
    category: IssueCategory,
    snapshot: Option<&DiagnosticsSnapshot>,
) -> Result<String> {
    let mut url = String::with_capacity(512);
    url.push_str(GITHUB_ISSUES_NEW_URL);
    url.push_str("?template=");
    url.push_str(&url_encode_component(category.template(), true));
    url.push_str("&labels=");
    url.push_str(&url_encode_component(category.labels_csv(), true));
    if let Some(title) = category.default_title() {
        url.push_str("&title=");
        url.push_str(&url_encode_component(title, true));
    }
    if let Some(snap) = snapshot {
        url.push_str("&diagnostics=");
        url.push_str(&url_encode_component(&snap.to_text(), true));
    }
    if !url.is_ascii() || url.len() > MAX_GITHUB_ISSUE_URL_BYTES {
        return Err(X5Error::UrlTooLong {
            actual: url.len(),
            limit: MAX_GITHUB_ISSUE_URL_BYTES,
        });
    }
    Ok(url)
}

/// Build a 1-click `"firmware-support"` GitHub Issue URL pre-filling the detected Fujifilm X half
/// firmware version, public `FPUPDATE.DAT` SHA-256, byte count, and optional non-PII
/// [`DiagnosticsSnapshot`] (zero firmware bytes uploaded; hard-capped at `<= 4,096` ASCII bytes).
pub fn build_firmware_support_issue_url(
    report: &FirmwareSupportReport,
    snapshot: Option<&DiagnosticsSnapshot>,
) -> Result<String> {
    let cat = IssueCategory::FirmwareSupport;
    let mut url = String::with_capacity(768);
    url.push_str(GITHUB_ISSUES_NEW_URL);
    url.push_str("?template=");
    url.push_str(&url_encode_component(cat.template(), true));
    url.push_str("&labels=");
    url.push_str(&url_encode_component(cat.labels_csv(), true));
    url.push_str("&title=");
    url.push_str(&url_encode_component(&report.issue_title(), true));
    url.push_str("&fw_version=");
    url.push_str(&url_encode_component(
        report.detected_version().unwrap_or("unknown"),
        true,
    ));
    if let Some(internal) = report.detected_internal_version() {
        url.push_str("&fw_internal_version=");
        url.push_str(&url_encode_component(internal, true));
    }
    url.push_str("&fw_sha256=");
    url.push_str(&url_encode_component(report.sha256(), true));
    url.push_str("&fw_size_bytes=");
    url.push_str(&report.size_bytes().to_string());
    if let Some(snap) = snapshot {
        let combined = format!("{}\n{}", snap.to_text(), report.to_text());
        url.push_str("&diagnostics=");
        url.push_str(&url_encode_component(&combined, true));
    }
    if !url.is_ascii() || url.len() > MAX_GITHUB_ISSUE_URL_BYTES {
        return Err(X5Error::UrlTooLong {
            actual: url.len(),
            limit: MAX_GITHUB_ISSUE_URL_BYTES,
        });
    }
    Ok(url)
}

/// Build a zero-account fallback `mailto:` link for a `"firmware-support"` request (zero firmware
/// bytes uploaded; hard-capped at `<= 2,000` ASCII bytes).
pub fn build_firmware_support_mailto_url(
    recipient: &str,
    report: &FirmwareSupportReport,
    snapshot: Option<&DiagnosticsSnapshot>,
) -> Result<String> {
    validate_mailto_recipient(recipient)?;
    let subject = format!("x.5: {}", report.issue_title());
    let body = match snapshot {
        Some(snap) => format!("{}\n{}", report.to_text(), snap.to_text()),
        None => report.to_text(),
    };
    let url = format!(
        "mailto:{recipient}?subject={}&body={}",
        url_encode_component(&subject, false),
        url_encode_component(&body, false),
    );
    if !url.is_ascii() || url.len() > MAX_MAILTO_URL_BYTES {
        return Err(X5Error::UrlTooLong {
            actual: url.len(),
            limit: MAX_MAILTO_URL_BYTES,
        });
    }
    Ok(url)
}

fn validate_mailto_recipient(recipient: &str) -> Result<()> {
    let Some((local, domain)) = recipient.split_once('@') else {
        return Err(X5Error::DiagnosticsInvalid(
            "mailto recipient must be a valid ASCII local@domain address".to_string(),
        ));
    };
    let valid_part = |s: &str| {
        !s.is_empty()
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b'+'))
    };
    if !valid_part(local) || !valid_part(domain) || !domain.contains('.') {
        return Err(X5Error::DiagnosticsInvalid(
            "mailto recipient contains invalid characters".to_string(),
        ));
    }
    Ok(())
}

/// Build a zero-account fallback `mailto:` link hard-capped at `<= 2,000` ASCII bytes (`§8.6.4`).
pub fn build_mailto_fallback_url(
    recipient: &str,
    category: IssueCategory,
    snapshot: Option<&DiagnosticsSnapshot>,
) -> Result<String> {
    validate_mailto_recipient(recipient)?;

    let mut url = format!(
        "mailto:{recipient}?subject={}",
        url_encode_component(category.fallback_subject(), false)
    );
    if let Some(snap) = snapshot {
        url.push_str("&body=");
        url.push_str(&url_encode_component(&snap.to_text(), false));
    }
    if !url.is_ascii() || url.len() > MAX_MAILTO_URL_BYTES {
        return Err(X5Error::UrlTooLong {
            actual: url.len(),
            limit: MAX_MAILTO_URL_BYTES,
        });
    }
    Ok(url)
}

/// Windows v1 detection contract (`SPEC.md` §8.3.2): checks `userAgentData.platform == "Windows"`
/// first, falling back to word-bounded case-insensitive `"Windows"` match on `userAgent`.
pub fn is_windows_platform(ua_ch_platform: Option<&str>, user_agent: Option<&str>) -> bool {
    if let Some(platform) = ua_ch_platform {
        return platform.trim().eq_ignore_ascii_case("windows");
    }
    let Some(ua) = user_agent else {
        return false;
    };
    contains_ascii_word_ignore_case(ua, "windows")
}

fn contains_ascii_word_ignore_case(haystack: &str, needle: &str) -> bool {
    let hb = haystack.as_bytes();
    let nb = needle.as_bytes();
    if nb.is_empty() || hb.len() < nb.len() {
        return false;
    }
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    for i in 0..=(hb.len() - nb.len()) {
        if hb[i..i + nb.len()].eq_ignore_ascii_case(nb) {
            let left_ok = i == 0 || !is_word(hb[i - 1]);
            let right_ok = i + nb.len() == hb.len() || !is_word(hb[i + nb.len()]);
            if left_ok && right_ok {
                return true;
            }
        }
    }
    false
}
