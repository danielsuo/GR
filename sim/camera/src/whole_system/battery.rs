//! Per-camera battery specifications, idle/preview [`PowerMode`]s, and exact
//! SI-mJ CPU + motor + idle-preview energy accounting.

use super::{CIPA_INTER_SHOT_S, MWH_TO_MJ};
use gr_af_core::{CameraProfile, PRE_TRIGGER_DUTY_WINDOW_MS};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Provenance tag documenting where a [`BatterySpec`]'s capacity and CIPA rating come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatteryProvenance {
    /// Published manufacturer battery pack rating and CIPA still-photo baseline.
    PublishedSpec,
    /// Representative class baseline for a synthetic reference `CameraProfile`.
    ReferenceClass,
    /// Derived from sensor diagonal for an arbitrary user-supplied `.toml` profile.
    DerivedCustom,
}

/// Physical battery pack and CIPA DC-002 baseline shooting-cycle parameters.
///
/// Invariant: `live_view_base_power_mw * cipa_inter_shot_s + capture_write_base_mj`
/// equals `capacity_mj() / cipa_baseline_shots` (within floating-point rounding).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatterySpec {
    pub pack_name: String,
    /// Nominal pack energy in milliwatt-hours (`mWh`).
    pub capacity_mwh: f64,
    /// Baseline CIPA still-photo rating per full charge (live-view / LCD or EVF).
    pub cipa_baseline_shots: f64,
    /// Inter-shot live-view cycle duration in seconds (CIPA DC-002: `30.0 s`).
    pub cipa_inter_shot_s: f64,
    /// Baseline camera live-view power (sensor + ISP + display + stabilization, `mW`).
    pub live_view_base_power_mw: f64,
    /// Baseline per-shot shutter, full-frame readout, compression, and card-write energy (`mJ`).
    pub capture_write_base_mj: f64,
    pub provenance: BatteryProvenance,
}

impl BatterySpec {
    /// Constructs a validated [`BatterySpec`] with `live_view_base_power_mw`
    /// solved cleanly so `live_view_base_power_mw * inter_shot_s + capture_write_base_mj`
    /// matches `capacity_mj / cipa_baseline_shots`.
    pub fn from_cipa(
        pack_name: impl Into<String>,
        capacity_mwh: f64,
        cipa_baseline_shots: f64,
        cipa_inter_shot_s: f64,
        capture_write_base_mj: f64,
        provenance: BatteryProvenance,
    ) -> Self {
        let cap_mwh = if capacity_mwh.is_finite() && capacity_mwh > 0.0 {
            capacity_mwh
        } else {
            6_000.0
        };
        let shots = if cipa_baseline_shots.is_finite() && cipa_baseline_shots >= 1.0 {
            cipa_baseline_shots
        } else {
            250.0
        };
        let interval_s = if cipa_inter_shot_s.is_finite() && cipa_inter_shot_s > 0.0 {
            cipa_inter_shot_s
        } else {
            CIPA_INTER_SHOT_S
        };
        let base_mj = (cap_mwh * MWH_TO_MJ) / shots;
        let cap_write = if capture_write_base_mj.is_finite() {
            capture_write_base_mj.clamp(0.0, base_mj * 0.5)
        } else {
            0.0
        };
        let lv_mw = (base_mj - cap_write) / interval_s;
        Self {
            pack_name: pack_name.into(),
            capacity_mwh: cap_mwh,
            cipa_baseline_shots: shots,
            cipa_inter_shot_s: interval_s,
            live_view_base_power_mw: lv_mw,
            capture_write_base_mj: cap_write,
            provenance,
        }
    }

    /// Returns the battery specification for any built-in [`CameraProfile`]
    /// (or a sensor-class-derived fallback for custom `.toml` profiles).
    pub fn for_profile(profile: &CameraProfile) -> Self {
        // Typical still-capture shutter + full readout + JPEG/RAW write overhead (~2.5–3.5 J).
        match profile.id.as_str() {
            // Ricoh DB-120: 3.85 V × 1,800 mAh = 6,930 mWh (24,948,000 mJ), 250 CIPA shots.
            "ricoh_gr4" => Self::from_cipa(
                "Ricoh DB-120 (3.85 V, 1,800 mAh)",
                6_930.0,
                250.0,
                CIPA_INTER_SHOT_S,
                2_500.0,
                BatteryProvenance::PublishedSpec,
            ),
            // Ricoh DB-110: 3.6 V × 1,350 mAh = 4,860 mWh, 200 CIPA shots.
            "ricoh_gr3" | "ricoh_gr3x" => Self::from_cipa(
                "Ricoh DB-110 (3.6 V, 1,350 mAh)",
                4_860.0,
                200.0,
                CIPA_INTER_SHOT_S,
                2_400.0,
                BatteryProvenance::PublishedSpec,
            ),
            // Fujifilm NP-W126S: 8.7 Wh (8,700 mWh), 310 CIPA shots (EVF live-view).
            "fuji_x100vi" => Self::from_cipa(
                "Fujifilm NP-W126S (8.7 Wh)",
                8_700.0,
                310.0,
                CIPA_INTER_SHOT_S,
                2_800.0,
                BatteryProvenance::PublishedSpec,
            ),
            // Fujifilm NP-W126S: 8.7 Wh (8,700 mWh), 425 CIPA shots (X-T30 III economy/LCD).
            "fuji_xt30iii" | "fuji_xt30iii_xc15_45" => Self::from_cipa(
                "Fujifilm NP-W126S (8.7 Wh)",
                8_700.0,
                425.0,
                CIPA_INTER_SHOT_S,
                2_600.0,
                BatteryProvenance::PublishedSpec,
            ),
            // Reference full-frame mirrorless pack (LP-E6NH / NP-FZ100 class).
            "ref_ff_dualpixel" => Self::from_cipa(
                "Reference FF 16.0 Wh",
                16_000.0,
                500.0,
                CIPA_INTER_SHOT_S,
                3_500.0,
                BatteryProvenance::ReferenceClass,
            ),
            // Reference compact APS-C contrast-only pack.
            "ref_compact_cdaf" => Self::from_cipa(
                "Reference Compact 5.0 Wh",
                5_000.0,
                220.0,
                CIPA_INTER_SHOT_S,
                2_200.0,
                BatteryProvenance::ReferenceClass,
            ),
            _ => {
                if profile.sensor().diagonal_mm() >= 38.0 {
                    Self::from_cipa(
                        "Custom FF-class 16.0 Wh",
                        16_000.0,
                        500.0,
                        CIPA_INTER_SHOT_S,
                        3_500.0,
                        BatteryProvenance::DerivedCustom,
                    )
                } else {
                    Self::from_cipa(
                        "Custom Compact-class 6.0 Wh",
                        6_000.0,
                        250.0,
                        CIPA_INTER_SHOT_S,
                        2_400.0,
                        BatteryProvenance::DerivedCustom,
                    )
                }
            }
        }
    }

    /// Total nominal battery capacity in millijoules (`mWh * 3,600`).
    #[inline]
    pub fn capacity_mj(&self) -> f64 {
        self.capacity_mwh * MWH_TO_MJ
    }

    /// Baseline non-AF energy per CIPA shot in millijoules (`capacity_mj / cipa_baseline_shots`).
    #[inline]
    pub fn cipa_base_mj_per_shot(&self) -> f64 {
        self.capacity_mj() / self.cipa_baseline_shots
    }

    /// Computes estimated shots per full charge given added AF energy per shot (`mJ`).
    #[inline]
    pub fn shots_for_added_mj(&self, added_mj_per_shot: f64) -> f64 {
        let extra = if added_mj_per_shot.is_finite() {
            added_mj_per_shot.max(0.0)
        } else {
            0.0
        };
        let denom = (self.cipa_base_mj_per_shot() + extra).max(1e-6);
        self.capacity_mj() / denom
    }
}

/// Idle/preview power mode governing behavior before the shutter button is pressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PowerMode {
    /// `0 mW` idle while carrying; executes at most one return-to-home move
    /// after a close-up/macro shot and quiet release dwell, then sleeps.
    ZeroIdleReturnHome,
    /// Sleeps at `0 mW` until the gyro detects a lift-and-level raise to shoot,
    /// runs one bounded pre-focus/park update, then sleeps again.
    RaiseToShoot,
    /// Pan-gated continuous subject tracking while toggled on / steady,
    /// enforcing the rolling 10 s `<= 2.5%` preview motor duty cap.
    ContinuousTrack,
    /// Explicit battery-cost control: un-gated full-rate preview compute and
    /// continuous motor chasing with no pan veto and no duty cap.
    NaiveAlwaysOnPreview,
}

impl PowerMode {
    /// All 4 power modes (3 deployable modes + 1 explicit naive battery-cost control).
    pub const ALL: [Self; 4] = [
        Self::ZeroIdleReturnHome,
        Self::RaiseToShoot,
        Self::ContinuousTrack,
        Self::NaiveAlwaysOnPreview,
    ];

    /// Whether this mode is an explicit un-gated battery-cost control.
    #[inline]
    pub const fn is_control(self) -> bool {
        matches!(self, Self::NaiveAlwaysOnPreview)
    }

    /// Whether the rolling 10 s `<= 2.5%` preview motor duty cap is enforced.
    #[inline]
    pub const fn enforces_preview_duty_cap(self) -> bool {
        matches!(self, Self::ContinuousTrack)
    }

    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::ZeroIdleReturnHome => "zero_idle_return_home",
            Self::RaiseToShoot => "raise_to_shoot",
            Self::ContinuousTrack => "continuous_track",
            Self::NaiveAlwaysOnPreview => "naive_always_on_preview",
        }
    }

    #[inline]
    pub const fn plain_label(self) -> &'static str {
        match self {
            Self::ZeroIdleReturnHome => "Zero-idle + return home",
            Self::RaiseToShoot => "Raise-to-shoot (1-shot)",
            Self::ContinuousTrack => "Continuous track (pan-gated)",
            Self::NaiveAlwaysOnPreview => "Naive always-on preview [control]",
        }
    }
}

/// Accounting bucket for SI-mJ energy billed during a simulated episode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnergyPhase {
    /// One-shot pre-trigger event window (post-macro release dwell, raise-to-shoot settle).
    /// Billed once per shot — never multiplied across the remaining CIPA carry interval.
    PreviewEvent,
    /// Representative steady-state / walk-and-pan carry idle window.
    /// Its measured mean power (`mW`) scales across the remaining CIPA inter-shot interval.
    PreviewCarry,
    /// Active focusing after half-press (AF-S / AF-C) or instant Full-Press Snap.
    ActiveAf,
}

/// Exact per-episode SI-mJ energy and preview motor duty-cycle accumulator.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EnergyLedger {
    pub preview_event_cpu_mj: f64,
    pub preview_event_motor_mj: f64,
    pub preview_event_hold_mj: f64,
    pub preview_event_duration_ms: f64,
    pub preview_event_motor_ms: f64,

    pub preview_carry_cpu_mj: f64,
    pub preview_carry_motor_mj: f64,
    pub preview_carry_hold_mj: f64,
    pub preview_carry_duration_ms: f64,
    pub preview_carry_motor_ms: f64,

    pub active_cpu_mj: f64,
    pub active_motor_mj: f64,
    pub active_hold_mj: f64,
    pub active_duration_ms: f64,
    pub active_motor_ms: f64,

    /// Peak rolling 10 s preview motor duty fraction observed in `[0, 1]`.
    pub max_preview_duty_10s: f64,
    /// `(end_t_ms, active_motor_ms)` records inside the rolling 10 s preview window.
    #[serde(skip)]
    preview_moves: VecDeque<(f64, f64)>,
}

impl EnergyLedger {
    pub fn record_duration(&mut self, phase: EnergyPhase, dt_ms: f64) {
        let dt = dt_ms.max(0.0);
        match phase {
            EnergyPhase::PreviewEvent => self.preview_event_duration_ms += dt,
            EnergyPhase::PreviewCarry => self.preview_carry_duration_ms += dt,
            EnergyPhase::ActiveAf => self.active_duration_ms += dt,
        }
    }

    pub fn record_cpu(&mut self, phase: EnergyPhase, cpu_ms: f64, active_power_mw: f64) {
        let mj = cpu_ms.max(0.0) * active_power_mw.max(0.0) * 1e-3;
        match phase {
            EnergyPhase::PreviewEvent => self.preview_event_cpu_mj += mj,
            EnergyPhase::PreviewCarry => self.preview_carry_cpu_mj += mj,
            EnergyPhase::ActiveAf => self.active_cpu_mj += mj,
        }
    }

    pub fn record_hold(&mut self, phase: EnergyPhase, hold_ms: f64, hold_power_mw: f64) {
        let mj = hold_ms.max(0.0) * hold_power_mw.max(0.0) * 1e-3;
        match phase {
            EnergyPhase::PreviewEvent => self.preview_event_hold_mj += mj,
            EnergyPhase::PreviewCarry => self.preview_carry_hold_mj += mj,
            EnergyPhase::ActiveAf => self.active_hold_mj += mj,
        }
    }

    pub fn record_motor(
        &mut self,
        phase: EnergyPhase,
        end_t_ms: f64,
        motor_ms: f64,
        drive_power_mw: f64,
    ) {
        let ms = motor_ms.max(0.0);
        let mj = ms * drive_power_mw.max(0.0) * 1e-3;
        match phase {
            EnergyPhase::PreviewEvent => {
                self.preview_event_motor_ms += ms;
                self.preview_event_motor_mj += mj;
                self.push_preview_move(end_t_ms, ms);
            }
            EnergyPhase::PreviewCarry => {
                self.preview_carry_motor_ms += ms;
                self.preview_carry_motor_mj += mj;
                self.push_preview_move(end_t_ms, ms);
            }
            EnergyPhase::ActiveAf => {
                self.active_motor_ms += ms;
                self.active_motor_mj += mj;
            }
        }
    }

    fn push_preview_move(&mut self, end_t_ms: f64, ms: f64) {
        if ms <= 0.0 {
            return;
        }
        self.preview_moves.push_back((end_t_ms, ms));
        let duty = self.preview_duty_at(end_t_ms);
        if duty > self.max_preview_duty_10s {
            self.max_preview_duty_10s = duty;
        }
    }

    /// Rolling 10 s preview motor duty fraction at timestamp `now_ms`.
    pub fn preview_duty_at(&mut self, now_ms: f64) -> f64 {
        let cutoff = now_ms - PRE_TRIGGER_DUTY_WINDOW_MS;
        while let Some(&(end_t, _)) = self.preview_moves.front() {
            if end_t <= cutoff {
                self.preview_moves.pop_front();
            } else {
                break;
            }
        }
        let sum_ms: f64 = self
            .preview_moves
            .iter()
            .map(|&(end_t, ms)| (end_t - cutoff).min(ms).max(0.0))
            .sum();
        (sum_ms / PRE_TRIGGER_DUTY_WINDOW_MS).clamp(0.0, 1.0)
    }

    /// Remaining motor-drive budget (`ms`) inside the rolling 10 s window under `max_duty`.
    pub fn remaining_preview_motor_ms(&mut self, now_ms: f64, max_duty: f64) -> f64 {
        let used = self.preview_duty_at(now_ms) * PRE_TRIGGER_DUTY_WINDOW_MS;
        (max_duty.max(0.0) * PRE_TRIGGER_DUTY_WINDOW_MS - used).max(0.0)
    }

    #[inline]
    pub fn preview_event_total_mj(&self) -> f64 {
        self.preview_event_cpu_mj + self.preview_event_motor_mj + self.preview_event_hold_mj
    }

    #[inline]
    pub fn preview_carry_measured_mj(&self) -> f64 {
        self.preview_carry_cpu_mj + self.preview_carry_motor_mj + self.preview_carry_hold_mj
    }

    /// Measured mean extra power (`mW`) during the `PreviewCarry` segment.
    #[inline]
    pub fn carry_idle_power_mw(&self) -> f64 {
        if self.preview_carry_duration_ms <= 1e-6 {
            0.0
        } else {
            self.preview_carry_measured_mj() / (self.preview_carry_duration_ms * 1e-3)
        }
    }

    /// Projects this episode's exact SI-mJ ledger onto a full CIPA DC-002 shot cycle.
    pub fn estimate_shot(&self, battery: &BatterySpec) -> ShotEnergyEstimate {
        let carry_mw = self.carry_idle_power_mw();
        let sim_preview_s =
            (self.preview_event_duration_ms + self.preview_carry_duration_ms) * 1e-3;
        let rem_carry_s = (battery.cipa_inter_shot_s - sim_preview_s).max(0.0);
        let idle_event_mj = self.preview_event_total_mj();
        let idle_carry_mj = self.preview_carry_measured_mj() + carry_mw * rem_carry_s;
        let idle_total_mj = idle_event_mj + idle_carry_mj;
        let active_motor_total_mj = self.active_motor_mj + self.active_hold_mj;
        let total_af_mj = self.active_cpu_mj + active_motor_total_mj + idle_total_mj;
        let est_shots = battery.shots_for_added_mj(total_af_mj);
        let idle_only_shots = battery.shots_for_added_mj(idle_total_mj);
        ShotEnergyEstimate {
            active_cpu_mj: self.active_cpu_mj,
            active_motor_mj: active_motor_total_mj,
            active_hold_mj: self.active_hold_mj,
            idle_preview_event_mj: idle_event_mj,
            idle_preview_carry_mj: idle_carry_mj,
            idle_preview_total_mj: idle_total_mj,
            total_af_energy_mj: total_af_mj,
            carry_idle_power_mw: carry_mw,
            measured_carry_duration_ms: self.preview_carry_duration_ms,
            measured_carry_mj: self.preview_carry_measured_mj(),
            cipa_baseline_shots: battery.cipa_baseline_shots,
            est_shots_per_charge: est_shots,
            shots_lost_vs_cipa: battery.cipa_baseline_shots - est_shots,
            idle_only_shots_lost: battery.cipa_baseline_shots - idle_only_shots,
            battery_pct_per_shot: 100.0 * total_af_mj / battery.capacity_mj().max(1e-6),
        }
    }
}

/// Per-shot SI-mJ energy breakdown and CIPA shots-per-charge projection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ShotEnergyEstimate {
    pub active_cpu_mj: f64,
    /// Active actuator drive + active hold energy (`mJ`).
    pub active_motor_mj: f64,
    pub active_hold_mj: f64,
    pub idle_preview_event_mj: f64,
    pub idle_preview_carry_mj: f64,
    pub idle_preview_total_mj: f64,
    pub total_af_energy_mj: f64,
    pub carry_idle_power_mw: f64,
    pub measured_carry_duration_ms: f64,
    pub measured_carry_mj: f64,
    pub cipa_baseline_shots: f64,
    pub est_shots_per_charge: f64,
    pub shots_lost_vs_cipa: f64,
    pub idle_only_shots_lost: f64,
    pub battery_pct_per_shot: f64,
}
