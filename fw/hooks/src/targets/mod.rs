//! Isolated per-camera `#![no_std]` AF hook & mailbox target descriptors
//! (plus `std`-gated host LLVM freestanding cave builders).
//!
//! Only targets with clean-room binary-verified hook sites and zero-flash
//! volatile cave layouts register here:
//! - [`ricoh_gr3`] — Ricoh GR III (`ricoh-gr-iii`, v2.21) & GR IIIx (`ricoh-gr-iiix`, v1.71)
//! - [`ricoh_gr4`] — Ricoh GR IV (`ricoh-gr-iv`, v1.21; re-exported at `gr_fw_hooks::gr4_v121`)
//!
//! Read-only and tether/simulation-only targets (Panasonic Lumix, Fujifilm X)
//! intentionally register zero code-cave hooks until binary verification and
//! reversible zero-flash RAM-trial invariants are proven.

use crate::contract::TargetHookContract;

pub mod ricoh_gr3;
pub mod ricoh_gr4;
pub mod ricoh_gr4_cfw_af;
pub mod ricoh_gr4_cfw_batt;
pub mod ricoh_gr4_cfw_gate;
pub mod ricoh_gr4_cfw_ui;
pub mod ricoh_gr4_cfw_wifi;

/// All binary-verified camera hook contracts registered in `gr-fw-hooks`.
pub const HOOK_TARGET_CONTRACTS: [TargetHookContract; 3] = [
    ricoh_gr3::RICOH_GR3_V221_HOOK_CONTRACT,
    ricoh_gr3::RICOH_GR3X_V171_HOOK_CONTRACT,
    ricoh_gr4::RICOH_GR4_V121_HOOK_CONTRACT,
];

/// Looks up a registered [`TargetHookContract`] by canonical target slug
/// (`ricoh-gr-iii`, `ricoh-gr-iiix`, `ricoh-gr-iv`) or legacy alias (`gr3`, `gr3x`, `gr4`),
/// returning `None` for read-only/tether-only or unknown targets.
pub fn hook_contract_for_target(slug_or_alias: &str) -> Option<&'static TargetHookContract> {
    let q = slug_or_alias.trim();
    if q.is_empty() {
        return None;
    }
    HOOK_TARGET_CONTRACTS.iter().find(|c| {
        c.target_slug.eq_ignore_ascii_case(q)
            || c.aliases.iter().any(|alias| alias.eq_ignore_ascii_case(q))
    })
}
