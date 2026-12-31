// Static, zero-backend configuration for the x.5 web app (SPEC.md §8.5, §8.6.4).
// Editing `feedback.fallbackUrl` requires zero Rust/WASM changes:
//   - ""                              -> zero-account path provides 1-click Copy Diagnostics
//   - "https://example.org/feedback"  -> appends ?category=<slug>&diagnostics=<encoded> (<= 4,096 B)
//   - "mailto:address@example.org"    -> builds RFC 6068 mailto: via x5-core (<= 2,000 B)
export const SITE_CONFIG = Object.freeze({
  repoUrl: "https://github.com/libimg/camera",
  licenseUrl: "https://github.com/libimg/camera/blob/main/fw/src/targets/fujifilm-x-half/LICENSE",
  specUrl: "https://github.com/libimg/camera/blob/main/docs/fujifilm-x-half.md",
  changelogUrl: "https://github.com/libimg/camera/blob/main/changelogs/fujifilm-x-half.md",
  cliUrl: "https://github.com/libimg/camera/tree/main/cli/fujifilm-x-half",
  releasesUrl: "https://github.com/libimg/camera/releases",
  windowsTrackingUrl:
    "https://github.com/libimg/camera/issues?q=is%3Aissue+is%3Aopen+label%3Awindows",
  fujifilmFirmwareUrl:
    "https://www.fujifilm-x.com/global/support/download/firmware/cameras/x-hf1/",
  appVersion: "v2.0.0-x.5.2",
  gitCommit: "dev",
  // Unified v2.0.0-x.5.2 ships 4-row `IMAGE SIZE -> L / M / S / L+RAW`, live-view `RAW` badge,
  // `D:\XHALF.OFF` SD runtime kill-switch, and hardened transactional in-camera DNG 1.4.0.0 (`DSCFxxxx.DNG`).
  nativeInCameraDng: true,
  feedback: Object.freeze({
    fallbackUrl: "",
  }),
});
