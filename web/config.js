// Static, zero-backend configuration for the GR web app / PWA.
//
// `flashInstallEnabled` mirrors `gr_fw::FLASH_INSTALL_ENABLED` (false). The UI
// and worker AND both flags, and Rust unconditionally fails closed with
// `E_FLASH_INSTALL_GATED` — flipping this JS value alone can never enable
// on-camera flash writes.
//
// Editing `feedback.fallbackUrl` requires zero Rust/WASM changes:
//   - ""                              -> zero-account path provides 1-click Copy Diagnostics
//   - "https://example.org/feedback"  -> appends ?category=<slug>&diagnostics=<encoded> (<= 4,096 B)
export const SITE_CONFIG = Object.freeze({
  repoUrl: "https://github.com/libimg/camera",
  specUrl: "https://github.com/libimg/camera/blob/main/SPEC.md",
  issuesUrl: "https://github.com/libimg/camera/issues",
  ricohSupportUrls: Object.freeze({
    gr3: "https://www.ricoh-imaging.co.jp/english/support/digital/gr3_s.html",
    gr3x: "https://www.ricoh-imaging.co.jp/english/support/digital/gr3x_s.html",
    gr4: "https://www.ricoh-imaging.co.jp/english/support/digital/gr4_s.html",
  }),
  appVersion: "v0.1.0",
  gitCommit: "dev",
  // Feature gates (honest status mirroring x.5's gated-flag convention):
  stageATrialEnabled: true,
  patchDryRunEnabled: true,
  flashInstallEnabled: false,
  feedback: Object.freeze({
    fallbackUrl: "",
  }),
});
