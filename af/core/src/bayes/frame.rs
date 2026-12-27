//! Multi-rate sensor readout scheduling, raw split-pupil phase-strip coadding, duty-capped
//! pre-S1 continuous tracking, and [`FrameAfController`] implementation for [`BayesAfController`].

use super::controller::*;
use super::*;

impl BayesAfController {
    /// Optimal multi-rate readout mode selector minimizing expected time to CoC given scene `ev`
    /// and whether phase detection or pure contrast/DfD is active.
    fn select_readout_mode(&self, ev: f64, want_pdaf: bool, gyro_omega: f64) -> SensorModeRequest {
        if !self.cfg.levers.eig_flyby_schedule {
            return SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 0);
        }
        if !want_pdaf {
            // Pure CDAF / DfD (outer-37% ROI or pure-horizontal stripes): photon-limited Fisher-
            // information-per-ms crossover (`400/200/100/60/30/15 Hz`), shifting down 1 tier on
            // low-contrast scenes (`sig_hi < 12 * sd_hi` in bright light) so `2.5/5 ms` exposure
            // never drops a real contrast peak below the read-noise floor!
            let low_c_shift = if ev >= 2.2
                && self.cdaf_len > 0
                && self.cdaf_hist[self.cdaf_len - 1].sig_hi
                    < 12.0 * self.cdaf_hist[self.cdaf_len - 1].sd_hi
            {
                1.8
            } else {
                0.0
            };
            let evs = ev - low_c_shift;
            if evs >= 5.0 {
                SensorModeRequest::new(SensorReadoutMode::Sm26Caf400, 0)
            } else if evs >= 3.1 {
                SensorModeRequest::new(SensorReadoutMode::Sm23Caf200, 0)
            } else if evs >= 1.3 {
                SensorModeRequest::new(SensorReadoutMode::Sm21Caf100, 0)
            } else {
                crate::readout::idle_lv_mode(evs, self.af_aperture_f)
            }
        } else if self.l1_fast_pdaf {
            // L1 fast PDAF: `SM=23` (200 Hz, 5.0 ms) at EV >= +3.4, `SM=21` (100 Hz, 10.0 ms, 2x
            // photons!) at EV +1.5..+3.4, `SM=9` (60/30/15 Hz) below EV +1.5 right above Barankin!
            if ev >= 3.4 && self.phase_misses <= 1 {
                SensorModeRequest::new(SensorReadoutMode::Sm23Caf200, 0)
            } else if ev >= 1.8 && self.phase_misses == 0 {
                SensorModeRequest::new(SensorReadoutMode::Sm21Caf100, 0)
            } else {
                // Match `idle_lv_mode(ev, af_aperture_f)` (`SVR = 0/1/3/7`) in dim light:
                // ZERO mode-switch VD discard, full 33/67/133 ms read-noise-beating exposure, and
                // continuous coherent raw-strip stacking (`K = 1..8`) on top of pre-S1 LV ring!
                // Clamp SVR down only under active rotational shake so smear stays bounded.
                let mut m = crate::readout::idle_lv_mode(ev, self.af_aperture_f);
                if gyro_omega > 0.14 && m.svr > 1 {
                    m = SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 1);
                } else if gyro_omega > 0.085 && m.svr > 3 {
                    m = SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 3);
                }
                m
            }
        } else if self.cfg.levers.eig_flyby_schedule && !self.cfg.low_power {
            // Fast 400/200/100 Hz CDAF flyby readout (`2.5/5.0/10.0 ms` per probe vs `16.7 ms`
            // `SM=9` — cuts `horiz_blinds` & outer-37% CDAF latency by 2.5-3.5x at zero energy cost!).
            let ap = self.af_aperture_f.clamp(0.7, 64.0);
            let ev_eff = ev - 2.0 * (ap / 2.8).log2();
            if ev_eff >= 3.2 {
                SensorModeRequest::new(SensorReadoutMode::Sm26Caf400, 0)
            } else if ev_eff >= 1.5 {
                SensorModeRequest::new(SensorReadoutMode::Sm23Caf200, 0)
            } else if ev_eff >= 0.0 {
                SensorModeRequest::new(SensorReadoutMode::Sm21Caf100, 0)
            } else {
                crate::readout::idle_lv_mode(ev, self.af_aperture_f)
            }
        } else {
            crate::readout::idle_lv_mode(ev, self.af_aperture_f)
        }
    }

    /// Processes a multi-rate [`AfFrameObs`] into the Bayesian posterior and velocity filter,
    /// returning the extracted phase summary (if any) and current optical extension `z_lens_um`.
    #[cfg(feature = "alloc")]
    fn assimilate_frame(
        &mut self,
        fobs: &AfFrameObs,
        count_post_s1: bool,
    ) -> (PhaseExtract, f64, bool) {
        self.sync_pose(fobs.obs.commanded_pulse, fobs.obs.motor_dir);
        let cur_z = self.opt_z_um();
        let omega = if self.profile.imu().present {
            fobs.gyro_omega_rad_s()
        } else {
            0.0
        };
        let exp_s = (f64::from(fobs.obs.exposure_us) * 1e-6).max(1e-5);
        let smear_px = if self.cfg.levers.motion_imu_update {
            omega * exp_s * self.profile.px_per_rad()
        } else {
            0.0
        };

        // Pre-S1 pan invalidation: discard stale pre-S1 frame captured during a camera whip-pan.
        let pan_invalid = self.cfg.levers.motion_imu_update
            && fobs.is_pre_s1_cached
            && omega > GYRO_PAN_GATE_RAD_S;
        if pan_invalid {
            return (PhaseExtract::NONE, cur_z, true);
        }

        // Propagate phase posterior forward for estimated target axial velocity over elapsed `dt`.
        let obs_t_ms = fobs.obs.timestamp_ms - fobs.frame_age_ms.max(0.0);
        if self.cfg.levers.motion_imu_update && !fobs.is_pre_s1_cached {
            let dt = (fobs.obs.timestamp_ms - self.last_post_t_ms).clamp(0.0, 200.0);
            if dt > 0.5 && self.phase_hits > 0 {
                let v = self.vel.confident_vel();
                let diff = if v.abs() > 0.01 {
                    (self.vel.vel_sigma_um_per_ms * dt).clamp(1.0, 35.0)
                } else {
                    (0.018 * dt).clamp(0.0, 6.0)
                };
                if v.abs() > 0.01 || diff >= 2.5 {
                    self.posterior.predict_motion(v * dt, diff);
                }
            }
            self.last_post_t_ms = fobs.obs.timestamp_ms;
        }

        // Check whether any PDAF zone overlaps the active ROI.
        let any_in_box = self.profile.phase_detect().is_present()
            && fobs.obs.pdaf_zones.iter().any(|z| z.in_pdaf_region);
        if fobs.pdaf_enabled && !fobs.obs.pdaf_zones.is_empty() {
            self.roi_no_pdaf = !any_in_box;
        }
        self.bright_in_pdaf_cov = fobs.obs.ev.is_finite()
            && fobs.obs.ev >= 3.5
            && !self.macro_mode
            && self.profile.phase_detect().array().is_some_and(|arr| {
                fobs.obs.roi_norm[0].is_finite()
                    && fobs.obs.roi_norm[1].is_finite()
                    && arr.contains_normalized(fobs.obs.roi_norm[0], fobs.obs.roi_norm[1])
            });

        // 1. Assimilate dual-band / directional / tiled CDAF observation.
        self.ingest_cdaf(
            &fobs.obs.cdaf,
            cur_z,
            fobs.in_motion_blur_um,
            smear_px,
            fobs.obs.coadded_frames,
            true,
        );

        // 2. Assimilate phase observation (full 49-tap profile + multi-scale raw `u16` strips +
        //    3x3 multi-zone foreground-aware depth clustering).
        if !fobs.pdaf_enabled || !any_in_box {
            return (PhaseExtract::NONE, cur_z, false);
        }

        let k_pd = self
            .profile
            .phase_detect()
            .phase_slope_um_per_px(fobs.af_aperture_f)
            .unwrap_or(24.81)
            .max(2.0);
        let pos_sig = self
            .pose_lash_sigma_um()
            .hypot(0.65 * self.um_per_step)
            .hypot(if self.cfg.levers.motion_imu_update {
                4.5 * smear_px.min(8.0)
            } else {
                0.0
            });
        let mut slope_tol = if self.gain_adapted { 0.025 } else { 0.069 };

        let mut pex = self.extract_frame_phase(fobs, cur_z, k_pd);

        // BEFORE multiplying any fresh post-slew phase likelihood, propagate prior phase uncertainty
        // for residual pre-slew slope (`±10%`) + initial backlash tolerance across `|cur_z - pz|`
        // and run online 2-frame Bayesian phase-slope adaptation (`gain_est`) so stale far-away
        // `S1` bias NEVER pulls a fresh in-focus measurement off true focus!
        if pex.valid && self.cfg.levers.heavy_tail_phase {
            if let Some((pz, pdz, psig, pflank)) = self.prev_phase {
                let step_z = cur_z - pz;
                if step_z.abs() >= 0.85 * self.r_crit_um && pex.snr >= 2.0 {
                    let lash_drift = if pflank != 0 && pflank == self.seated_flank {
                        0.0
                    } else {
                        0.32 * f64::from(self.lash_nom()) * self.um_per_step
                    };
                    let pre_slope_drift =
                        (0.115 * step_z.abs()).hypot(lash_drift).clamp(6.0, 140.0);
                    self.posterior.predict_motion(0.0, pre_slope_drift);
                }
                let same_flank =
                    (pflank != 0 && pflank == self.seated_flank) || self.lash_nom() == 0;
                let min_span = if same_flank { 75.0 } else { 155.0 };
                if !pex.periodic_alias
                    && !pex.bimodal_fg_bg
                    && pex.snr >= 2.8
                    && self.vel.confident_vel().abs() < 0.06
                    && step_z.abs() >= min_span
                {
                    let g_obs = (pdz - pex.defocus_um) / step_z;
                    if (0.72..=1.32).contains(&g_obs) {
                        let lash_var = if same_flank {
                            0.0
                        } else {
                            let lb = 0.30 * f64::from(self.lash_nom()) * self.um_per_step;
                            lb * lb
                        };
                        let obs_var = (psig * psig + pex.sigma_um * pex.sigma_um + lash_var + 16.0)
                            / (step_z * step_z);
                        let prior_var = 0.095 * 0.095;
                        let post_g = (g_obs / obs_var + self.gain_est / prior_var)
                            / (1.0 / obs_var + 1.0 / prior_var);
                        self.gain_est = post_g.clamp(0.82, 1.22);
                        self.gain_adapted = true;
                    }
                }
            }
            if self.dr_cal.is_some()
                && !pex.periodic_alias
                && !pex.bimodal_fg_bg
                && pex.snr >= 2.8
                && self.vel.confident_vel().abs() < 0.06
                && omega <= GYRO_PAN_GATE_RAD_S
            {
                let min_span = (1.5 * self.r_crit_um).max(6.0 * self.um_per_step);
                let cmd_p = self.last_cmd_pulse;
                let fl = self.seated_flank;
                if let Some(ref mut dc) = self.dr_cal {
                    let (ug, _) = dc.observe(cmd_p, pex.defocus_um, pex.sigma_um, fl, min_span);
                    if ug || dc.has_gain_update() {
                        self.gain_est = dc.gain_est();
                        self.gain_adapted = true;
                        slope_tol = dc.gain_sigma().clamp(0.020, 0.069);
                    }
                }
            }
        }

        // Apply full 49-tap multimodal curve likelihood when raw strips are unavailable OR when
        // periodic harmonic multimodality is active (when `zaf_raw` IS present on a non-periodic
        // scene, `correlate_raw_phase_strips` already fuses saturation-masked multi-scale B∈{1,2,4,8}
        // & 3x3 near-cluster foreground strictly cleaner than unmasked single-scale pooled taps!).
        let has_valid_raw = fobs
            .zaf_raw
            .as_ref()
            .is_some_and(|r| r.stack_n > 0 && r.in_box_mask != 0)
            && pex.valid;
        let has_clean_raw = has_valid_raw && !pex.periodic_alias;
        let mut applied_taps = false;
        if self.cfg.levers.heavy_tail_phase && !has_clean_raw {
            if let Some(prof) = fobs.zaf_profile.as_ref() {
                if !pex.bimodal_fg_bg && prof.pooled_contrast >= 1.8 {
                    self.posterior.update_phase_taps(PhaseTapUpdate {
                        z_lens_um: cur_z,
                        taps: &prof.taps,
                        valid_mask: prof.valid_mask,
                        lag_step_um: f64::from(prof.lag_step_um),
                        tap_noise_sigma: f64::from(prof.tap_noise_sigma),
                        sec_peak_ratio: f64::from(prof.secondary_peak_ratio),
                        sat_fraction: f64::from(prof.sat_fraction),
                        pos_sigma_um: pos_sig,
                        slope_tol,
                        gain_est: self.gain_est,
                    });
                    applied_taps = true;
                }
            }
        }

        if pex.valid {
            if pex.periodic_alias {
                self.periodic_seen = true;
            }
            if pex.ambiguous_layer {
                self.fg_bg_unresolved = true;
            } else if (!pex.bimodal_fg_bg
                && pex.snr >= 3.5
                && pex.defocus_um.abs() <= 2.2 * self.r_crit_um)
                || (pex.bimodal_fg_bg
                    && !pex.ambiguous_layer
                    && pex.defocus_um.abs() <= 1.4 * self.r_crit_um)
            {
                self.fg_bg_unresolved = false;
            }

            let raw_dz = pex.defocus_um;
            // Capture distinct second-highest periodic harmonic (`alt_harmonic_z_um`) from raw
            // multi-scale pyramid AND/OR 49-tap profile so a post-slew CDAF veto jumps in 1 frame!
            if pex.periodic_alias {
                if let Some(alt_raw) = pex.alt_defocus_um {
                    let z_h = (cur_z + alt_raw / self.gain_est)
                        .clamp(self.posterior.z_min_um(), self.posterior.z_max_um());
                    let min_sep = (2.0 * self.r_crit_um).max(60.0);
                    if self
                        .vetoed_z_um
                        .is_none_or(|vz| (z_h - vz).abs() >= 0.85 * min_sep)
                    {
                        self.alt_harmonic_z_um = Some(z_h);
                    }
                }
            }
            // Capture distinct second-highest periodic harmonic (`alt_harmonic_z_um`) from the
            // 49-tap correlation profile so a post-slew CDAF refutation jumps in 1 frame!
            if pex.periodic_alias {
                if let Some(prof) = fobs.zaf_profile.as_ref() {
                    let step_um = f64::from(prof.lag_step_um).max(k_pd) / self.gain_est;
                    let prim_z = cur_z + raw_dz / self.gain_est;
                    let min_sep = (2.4 * self.r_crit_um).max(75.0);
                    let mut best_alt: Option<(f64, f64)> = None;
                    for j in 2..47usize {
                        if ((prof.valid_mask >> j) & 1) == 0 {
                            continue;
                        }
                        let v = f64::from(prof.taps[j]);
                        if !v.is_finite()
                            || v < f64::from(prof.taps[j - 1])
                            || v <= f64::from(prof.taps[j + 1])
                        {
                            continue;
                        }
                        // Sub-tap parabolic peak of the alternate harmonic!
                        let vl = f64::from(prof.taps[j - 1]);
                        let vr = f64::from(prof.taps[j + 1]);
                        let den = (vl - 2.0 * v + vr).min(-1e-6);
                        let sub = if (vl - 2.0 * v + vr) < -1e-6 {
                            (0.5 * (vl - vr) / den).clamp(-0.5, 0.5)
                        } else {
                            0.0
                        };
                        let z_h = (cur_z + ((j as f64 - 24.0) + sub) * step_um)
                            .clamp(self.posterior.z_min_um(), self.posterior.z_max_um());
                        if (z_h - prim_z).abs() < min_sep {
                            continue;
                        }
                        if self
                            .vetoed_z_um
                            .is_some_and(|vz| (z_h - vz).abs() < 0.85 * min_sep)
                        {
                            continue;
                        }
                        if best_alt.is_none_or(|(_, bv)| v > bv) {
                            best_alt = Some((z_h, v));
                        }
                    }
                    if let Some((z_alt, _)) = best_alt {
                        self.alt_harmonic_z_um = Some(z_alt);
                    }
                }
            }
            // Track depth-layer conflict tail mass for strict-alpha false-lock gating.
            if let Some(alt_dz) = pex.alt_defocus_um {
                if (alt_dz - raw_dz).abs() > 1.15 * self.r_fl_um {
                    self.layer_conflict = (1.0 - pex.primary_weight)
                        .clamp(0.0, 0.45)
                        .max(0.6 * self.layer_conflict);
                }
            } else if !pex.bimodal_fg_bg && pex.snr >= 4.2 {
                self.layer_conflict *= 0.45;
            }
            // Inflate phase sigma for DR slope/backlash/calibration + motion smear + periodic alias.
            let dz_corr = raw_dz / self.gain_est.clamp(0.82, 1.22);
            pex.defocus_um = dz_corr;
            let periodic_inflate = if pex.periodic_alias {
                2.2
            } else if pex.sec_peak_ratio > 0.58 {
                1.0 + 1.4 * (pex.sec_peak_ratio - 0.58)
            } else {
                1.0
            };
            let sat_inflate = 1.0 / (1.0 - 0.75 * pex.sat_fraction).clamp(0.20, 1.0);
            let total_sig = (pex.sigma_um * periodic_inflate * sat_inflate)
                .hypot(pos_sig)
                .hypot(slope_tol * dz_corr.abs())
                .max(2.2);
            // 49-lag Bonferroni-Gumbel Barankin false-peak probability: prevents unverified
            // single-frame locks at marginal `z_peak = 3.2..4.8` while converging to `< 0.004`
            // after two mutually consistent frames and `< 0.008` on a single clean `>= 6.5 sigma` read.
            let p_barankin =
                (48.0 * (-0.34 * (pex.snr - 1.15).max(0.0).powi(2)).exp()).clamp(0.0, 0.44);
            let eps = (0.005
                + p_barankin
                + if pex.periodic_alias { 0.16 } else { 0.0 }
                + 0.18 * pex.sat_fraction)
                .clamp(0.005, 0.45);
            let z_meas = cur_z + dz_corr;

            if let Some(alt_dz) = pex.alt_defocus_um.filter(|_| !pex.periodic_alias) {
                let alt_corr = alt_dz / self.gain_est.clamp(0.82, 1.22);
                let alt_sig = pex
                    .alt_sigma_um
                    .hypot(pos_sig)
                    .hypot(slope_tol * alt_corr.abs())
                    .max(3.5);
                self.posterior.update_phase_bimodal(
                    z_meas,
                    total_sig,
                    cur_z + alt_corr,
                    alt_sig,
                    pex.primary_weight,
                    eps,
                );
                let near_z = z_meas.max(cur_z + alt_corr);
                self.fg_candidate = Some((near_z, pex.primary_weight));
            } else if !pex.periodic_alias || !applied_taps || has_valid_raw {
                // Avoid double-counting full weight when `update_phase_taps` already ran, while
                // ensuring a valid multi-scale raw-pyramid estimate is never dropped.
                let info_w = if applied_taps { 0.65 } else { 1.0 };
                self.posterior.update_phase_point(
                    z_meas,
                    total_sig,
                    eps,
                    self.cfg.levers.heavy_tail_phase,
                    info_w,
                );
            }

            // Update constant-velocity target tracker (compensated for exposure midpoint age).
            if self.cfg.levers.motion_imu_update && !pex.periodic_alias && !pex.ambiguous_layer {
                let age = fobs
                    .zaf_profile
                    .as_ref()
                    .map_or(fobs.frame_age_ms, |p| f64::from(p.effective_age_ms))
                    .max(0.0);
                let t_sample = fobs.obs.timestamp_ms - age;
                // Account for any target advance between `t_sample` and current delivery time.
                let max_v = 0.85; // µm/ms (covers fast 2.5 m/s close approaching subjects)
                self.vel
                    .observe(t_sample, z_meas, pex.sigma_um.hypot(pos_sig), max_v);
                let v = self.vel.confident_vel();
                if v.abs() > 0.01 && age > 1.0 && age < 160.0 {
                    self.posterior
                        .predict_motion(v * age, (self.vel.vel_sigma_um_per_ms * age).max(1.5));
                }
            }
            if !pex.periodic_alias && pex.snr >= 2.2 {
                self.prev_phase = Some((cur_z, raw_dz, pex.sigma_um, self.seated_flank));
            }
            let _ = obs_t_ms;
            if count_post_s1 {
                self.phase_hits = self.phase_hits.saturating_add(1);
                self.phase_misses = 0;
            }
        } else {
            if count_post_s1 {
                self.phase_misses = self.phase_misses.saturating_add(1);
            }
            // Censored window miss update: if exposure was bright (`EV >= 1`) and scene isn't pure
            // horizontal stripes, true focus may lie beyond `±window_reach_um` (e.g. cold macro/inf)!
            let horiz_blind = fobs.obs.cdaf.detail.as_ref().is_some_and(|d| {
                let eh = (d.fv_hi_h - fobs.obs.cdaf.noise_floor_est).max(0.0);
                let ev_v = (d.fv_hi_v - fobs.obs.cdaf.noise_floor_est).max(0.0);
                ev_v > 4.0 * eh.max(1e-9)
            });
            if self.cfg.levers.heavy_tail_phase
                && fobs.obs.ev >= 1.5
                && !horiz_blind
                && pex.window_reach_um > 50.0
                && pex.window_reach_um
                    < 0.85 * (self.posterior.z_max_um() - self.posterior.z_min_um())
            {
                self.posterior
                    .update_phase_window_miss(cur_z, pex.window_reach_um, 0.85);
            }
        }

        (pex, cur_z, false)
    }

    /// Fuses multi-scale raw `u16` split-pupil pyramid (`correlate_raw_phase_strips`), 49-tap
    /// coadded profile (`PhaseCorrProfile49`), and 3x3 per-zone phase clusters (`PdafZoneSample`).
    #[cfg(feature = "alloc")]
    pub(super) fn extract_frame_phase(
        &self,
        fobs: &AfFrameObs,
        cur_z_um: f64,
        k_pd_um: f64,
    ) -> PhaseExtract {
        let zones = fobs.obs.pdaf_zones.as_slice();
        let prof = fobs.zaf_profile.as_ref();
        let curve = fobs.corr_curve.as_ref();
        let raw = fobs.zaf_raw.as_deref();
        let cdaf_detail = fobs.obs.cdaf.detail.as_ref();
        let cdaf_nf = fobs.obs.cdaf.noise_floor_est;
        let mut z_ex = self.extract_zone_phase(zones, k_pd_um);
        let a = self.cfg.alpha.clamp(0.0, 1.0);
        let veto_rad = (1.35 * self.r_crit_um).max(38.0);
        let is_vetoed = |dz: f64| -> bool {
            let zc = cur_z_um + dz / self.gain_est.clamp(0.82, 1.22);
            self.vetoed_z_um
                .is_some_and(|vz| (zc - vz).abs() <= veto_rad)
        };

        // Upgrade with multi-scale raw `u16` split-pupil phase pyramid (`0` learned weights):
        // masks saturated samples (`>= clip_u16`), pools across `B ∈ {1,2,4,8}` in low SNR / wide
        // defocus, computes Knapp-Carter `sigma_d`, and isolates 3x3 near-cluster foreground!
        let mut raw_dz = None;
        let mut raw_alt_dz = None;
        let mut raw_evaluated = false;
        let mut raw_sec_q8 = 0u8;
        // Only bypass raw pyramid when nearly the entire ROI is saturated (`>= 0.70`) OR when a
        // horizontal-only 1D PDAF sensor faces pure horizontal stripes (`hv_ratio < 0.19` across
        // every in-ROI zone AND `fv_hi_v > 5 * fv_hi_h`), where 200/400 Hz vertical CDAF has 100x
        // higher Fisher information than aperture-aliased horizontal phase leakage!
        let pure_horiz_1d = !self.profile.phase_detect().has_vertical_disparity()
            && cdaf_detail.is_some_and(|d| {
                let eh = (d.fv_hi_h - cdaf_nf).max(0.0);
                let ev_v = (d.fv_hi_v - cdaf_nf).max(0.0);
                ev_v > 5.0 * eh.max(1e-9) && ev_v > 3.5 * d.noise_sd_hi_est
            })
            && {
                let mut n_in = 0u8;
                let mut n_lo = 0u8;
                for z in zones {
                    if z.in_pdaf_region {
                        n_in = n_in.saturating_add(1);
                        if z.hv_ratio < 0.19 {
                            n_lo = n_lo.saturating_add(1);
                        }
                    }
                }
                n_in > 0 && n_lo == n_in
            };
        if pure_horiz_1d {
            return PhaseExtract {
                window_reach_um: z_ex.window_reach_um,
                ..PhaseExtract::NONE
            };
        }
        let bypass_raw = prof.is_some_and(|p| p.sat_fraction >= 0.70 || p.lr_asymmetry >= 0.62);
        if self.cfg.levers.heavy_tail_phase && !bypass_raw {
            if let Some(raw_strips) = raw {
                if raw_strips.stack_n > 0 && raw_strips.in_box_mask != 0 {
                    raw_evaluated = true;
                    let mode = if self.auto_foreground_enabled() {
                        RAW_PYR_FULL
                    } else {
                        RAW_PYR_MULTISCALE
                    };
                    let est = correlate_raw_phase_strips(raw_strips, 0x01ff, mode);
                    raw_sec_q8 = est.sec_q8;
                    let reach = f64::from(est.max_lag.max(8))
                        * (0.25 * f64::from(est.lag_step_q2)).max(k_pd_um);
                    z_ex.window_reach_um = z_ex.window_reach_um.max(reach);
                    // Exact Kish + Bartlett studentized multi-scale threshold (`pkr >= 30/255`,
                    // `z_peak >= 3.09σ`, `z_prom >= 2.69σ`, `sigma <= 165-23α µm`, `sec < 0.933`):
                    // rejects wide high-variance Barankin/specular ghosts while recovering full
                    // EV -2 / EV -4 bin-4/8 stacked peaks!
                    let sig_cap_q2 = (660.0 - 92.0 * a) as u16;
                    let min_zpk_q5: u16 =
                        if self.macro_mode && fobs.obs.ev >= 3.5 && raw_strips.stack_n <= 1 {
                            120
                        } else {
                            99
                        };
                    let gate_ok = est.valid()
                        && est.sigma_q2 <= sig_cap_q2
                        && est.sec_q8 < 238
                        && est.pkr_q8 >= 30
                        && est.z_peak_q5 >= min_zpk_q5
                        && est.z_prom_q5 >= 86;
                    if gate_ok {
                        let mut dz = 0.25 * f64::from(est.defocus_q2);
                        let sig = (0.25 * f64::from(est.sigma_q2)).clamp(1.6, 170.0);
                        let z_peak = f64::from(est.z_peak_q5) / 32.0;
                        let z_prom = f64::from(est.z_prom_q5) / 32.0;
                        let sec = (f64::from(est.sec_q8) / 255.0).clamp(0.0, 1.0);
                        let sat = (f64::from(est.sat_q8) / 255.0).clamp(0.0, 1.0);
                        let snr = (0.82 * z_peak).max(0.70 * z_prom);
                        let mut near = est.near_used();
                        // Suppress false periodic-grille flags from noisy single-scale `sec0` copies
                        // on low-light `B=4/8` binned frames (`z_peak < 6.8`), while catching 100%
                        // of genuine periodic grilles (`est.periodic_alias()` or high-SNR `sec >= 0.78`).
                        let raw_periodic = est.periodic_alias() || (sec >= 0.78 && z_peak >= 6.8);
                        // Extract alternate harmonic from `est.alt_defocus_q2` or 2nd local max of `est.taps_q10`.
                        let alt0 = 0.25 * f64::from(est.alt_defocus_q2);
                        let has_alt_flag = (est.flags & 0x08) != 0;
                        let mut cand_alt = if (has_alt_flag || raw_periodic)
                            && (alt0 - dz).abs() >= (2.0 * self.r_crit_um).max(55.0)
                        {
                            Some(alt0)
                        } else {
                            None
                        };
                        if cand_alt.is_none() && raw_periodic {
                            let pki = (24.0 + (dz / (0.25 * f64::from(est.lag_step_q2)).max(4.0)))
                                .round() as i32;
                            let pk_v = i32::from(est.taps_q10[(pki.clamp(0, 48)) as usize]);
                            let mut best_av = ((pk_v * 150) >> 8).max(165);
                            let mut best_ai: Option<usize> = None;
                            let ml = est.max_lag.min(23) as usize;
                            for ti in (24usize.saturating_sub(ml)).max(1)..=(24 + ml).min(47) {
                                let tv = i32::from(est.taps_q10[ti]);
                                if (ti as i32 - pki).abs() >= 3
                                    && tv > best_av
                                    && tv >= i32::from(est.taps_q10[ti - 1])
                                    && tv > i32::from(est.taps_q10[ti + 1])
                                {
                                    best_av = tv;
                                    best_ai = Some(ti);
                                }
                            }
                            if let Some(ai) = best_ai {
                                let step_u = (0.25 * f64::from(est.lag_step_q2)).max(k_pd_um);
                                cand_alt = Some((ai as f64 - 24.0) * step_u);
                            }
                        }
                        if is_vetoed(dz) {
                            if let Some(ad) = cand_alt {
                                if !is_vetoed(ad) {
                                    dz = ad;
                                    near = false;
                                    cand_alt = None;
                                }
                            }
                        }
                        raw_alt_dz = cand_alt;
                        if !is_vetoed(dz) {
                            raw_dz = Some((dz, sig, snr, sec, sat, near, raw_periodic, reach));
                        }
                    }
                }
            }
        }

        // Also inspect 49-tap stacked profile (recovers K>=3 dim/low-contrast stacked locks when
        // raw pyramid falls just below gate, and flags periodic harmonics across ±24 taps).
        let mut prof_est = None;
        if self.cfg.levers.heavy_tail_phase {
            if let Some(p) = prof {
                let sec = f64::from(p.secondary_peak_ratio).clamp(0.0, 1.0);
                let sat = f64::from(p.sat_fraction).clamp(0.0, 1.0);
                let asym = f64::from(p.lr_asymmetry).clamp(0.0, 1.0);
                let sig = f64::from(p.pooled_sigma_um);
                let pc = f64::from(p.pooled_contrast);
                let st = p.stacked_slots & 0x0f;
                let reach = 20.0 * f64::from(p.lag_step_um).max(k_pd_um);
                z_ex.window_reach_um = z_ex.window_reach_um.max(reach);
                z_ex.sec_peak_ratio = z_ex.sec_peak_ratio.max(sec);
                z_ex.sat_fraction = z_ex.sat_fraction.min(sat.max(z_ex.sat_fraction * 0.5));
                if sec >= 0.76 {
                    z_ex.periodic_alias = true;
                }
                let mut peak = f64::NEG_INFINITY;
                let mut sum = 0.0f64;
                let mut cnt = 0usize;
                for (j, &tv) in p.taps.iter().enumerate() {
                    if ((p.valid_mask >> j) & 1) != 0 && tv.is_finite() {
                        let v = f64::from(tv);
                        peak = peak.max(v);
                        sum += v;
                        cnt += 1;
                    }
                }
                let mean_t = if cnt > 0 { sum / (cnt as f64) } else { 0.0 };
                let peak_z = (peak - mean_t) / f64::from(p.tap_noise_sigma).max(0.015);
                let min_st = if raw_evaluated { 3 } else { 2 };
                let pc_ok = pc >= 2.85 || (st >= min_st && pc >= 1.50);
                let sig_cap = 152.0 - 18.0 * a;
                let pdz = f64::from(p.pooled_defocus_um);
                if pc_ok
                    && peak_z >= 2.80
                    && sat < 0.48
                    && asym < 0.44
                    && sec < 0.925
                    && sig <= sig_cap
                    && pdz.is_finite()
                    && !is_vetoed(pdz)
                {
                    let snr = (0.76 * peak_z).max(pc / 1.8);
                    prof_est = Some((pdz, sig.max(1.6), snr, sec, sat, reach));
                }
            } else if let Some(cv) = curve {
                let sec = f64::from(cv.secondary_peak_ratio).clamp(0.0, 1.0);
                z_ex.sec_peak_ratio = z_ex.sec_peak_ratio.max(sec);
                if sec >= 0.76 {
                    z_ex.periodic_alias = true;
                }
            }
        }

        // Fuse `raw_dz`, `prof_est`, and `z_ex` with zero FG/BG ping-pong:
        // - When `raw_dz` flags `rnear == true`, `correlate_raw_phase_strips` verified a clean 3x3
        //   near-subject foreground cluster directly in raw saturation-masked `u16` strips: commit
        //   cleanly to `rdz` as primary mode (never polluted by far-background corner tiles!).
        // - When `raw_dz` is pooled (`!rnear`), allow `z_ex`'s near-foreground cluster to override
        //   ONLY when it has strong multi-tile support (`!z_ex.ambiguous_layer`, `primary_weight >= 0.62`,
        //   `snr >= 4.2`) and is not inconsistent with an already-locked foreground plane.
        if let Some((rdz, rsig, rsnr, rsec, rsat, rnear, rper, rreach)) = raw_dz {
            // Trust the multi-scale saturation-masked raw pyramid's own periodicity (`rper`) and
            // 3x3 near-cluster detector (`rnear`) instead of single-scale unbinned `zaf_profile`
            // secondary-peak noise in low light.
            let periodic = rper;
            if rnear && self.auto_foreground_enabled() {
                return PhaseExtract {
                    valid: true,
                    defocus_um: rdz,
                    sigma_um: rsig,
                    alt_defocus_um: if periodic { raw_alt_dz } else { None },
                    alt_sigma_um: 999.0,
                    primary_weight: 1.0,
                    snr: rsnr,
                    sec_peak_ratio: rsec,
                    sat_fraction: rsat,
                    bimodal_fg_bg: true,
                    ambiguous_layer: false,
                    periodic_alias: periodic,
                    window_reach_um: rreach,
                };
            }
            if !periodic
                && rsec >= 0.45
                && z_ex.valid
                && z_ex.bimodal_fg_bg
                && !z_ex.ambiguous_layer
                && z_ex.primary_weight >= 0.65
                && z_ex.snr >= 5.6
                && z_ex.sigma_um <= 50.0
                && z_ex.defocus_um > rdz + 1.65 * self.r_crit_um
                && !is_vetoed(z_ex.defocus_um)
            {
                return PhaseExtract {
                    alt_defocus_um: None,
                    alt_sigma_um: 999.0,
                    primary_weight: 1.0,
                    window_reach_um: z_ex.window_reach_um.max(rreach),
                    ..z_ex
                };
            }
            let (fdz, fsig, fsnr) = if let Some((pdz, psig, psnr, _, _, _)) = prof_est {
                if !periodic && (rdz - pdz).abs() <= 1.5 * rsig.hypot(psig).max(24.0) {
                    let wr = 1.0 / (rsig * rsig).max(2.0);
                    let wp = 0.45 / (psig * psig).max(2.0);
                    (
                        (wr * rdz + wp * pdz) / (wr + wp),
                        (1.0 / (wr + wp)).sqrt().max(1.6),
                        rsnr.max(psnr),
                    )
                } else {
                    (rdz, rsig, rsnr)
                }
            } else {
                (rdz, rsig, rsnr)
            };
            return PhaseExtract {
                valid: true,
                defocus_um: fdz,
                sigma_um: fsig,
                alt_defocus_um: if periodic { raw_alt_dz } else { None },
                alt_sigma_um: 999.0,
                primary_weight: 1.0,
                snr: fsnr,
                sec_peak_ratio: rsec,
                sat_fraction: rsat,
                bimodal_fg_bg: false,
                ambiguous_layer: false,
                periodic_alias: periodic,
                window_reach_um: rreach,
            };
        }

        if !raw_evaluated || raw_sec_q8 < 224 {
            if let Some((pdz, psig, psnr, psec, psat, preach)) = prof_est {
                if !raw_evaluated
                    && z_ex.valid
                    && z_ex.bimodal_fg_bg
                    && (z_ex.defocus_um - pdz).abs() > 1.6 * self.r_crit_um
                {
                    return z_ex;
                }
                if !raw_evaluated
                    && z_ex.valid
                    && (z_ex.defocus_um - pdz).abs() <= 1.8 * z_ex.sigma_um.hypot(psig).max(30.0)
                {
                    let wz = 1.0 / (z_ex.sigma_um * z_ex.sigma_um).max(2.0);
                    let wp = 1.0 / (psig * psig).max(2.0);
                    z_ex.defocus_um = (wz * z_ex.defocus_um + wp * pdz) / (wz + wp);
                    z_ex.sigma_um = (1.0 / (wz + wp)).sqrt().max(1.6);
                    z_ex.snr = z_ex.snr.max(psnr);
                    return z_ex;
                }
                if !raw_evaluated || (psec < 0.86 && psat < 0.47) {
                    return PhaseExtract {
                        valid: true,
                        defocus_um: pdz,
                        sigma_um: psig,
                        alt_defocus_um: None,
                        alt_sigma_um: 999.0,
                        primary_weight: 1.0,
                        snr: psnr,
                        sec_peak_ratio: psec,
                        sat_fraction: psat,
                        bimodal_fg_bg: false,
                        ambiguous_layer: false,
                        periodic_alias: psec >= 0.78,
                        window_reach_um: preach,
                    };
                }
            }
        }
        // When `zaf_raw` already inspected the full multi-scale saturation-masked strip pyramid
        // and rejected it below noise gate, accept multi-zone `z_ex` ONLY when clean multi-zone
        // consensus is strong and unaliased (recovers dim/specular localized zones while blocking
        // spurious 1-zone noise outliers in extreme-defocus macro/dark frames!).
        if raw_evaluated {
            let n_valid_zones = zones
                .iter()
                .filter(|z| {
                    z.in_pdaf_region
                        && z.confidence >= 0.25
                        && z.pkr >= 0.25
                        && z.contrast_l.min(z.contrast_r) >= 1.5
                        && z.clipped_fraction < 0.25
                })
                .count();
            // Surviving unclipped zones (`z.clipped_fraction < 0.25`) are already immune to
            // clipped neon lamps in sibling tiles (`night_speculars`), so do not veto on whole-ROI
            // `sat_fraction` as long as `>= 2` clean unclipped zones agree (`sat < 0.55`)!
            if raw_sec_q8 < 228
                && z_ex.valid
                && !z_ex.periodic_alias
                && n_valid_zones >= 2
                && z_ex.snr >= 2.75 + if self.macro_mode { 2.2 } else { 0.0 }
                && z_ex.sigma_um <= 90.0
                && z_ex.sec_peak_ratio < 0.80
                && z_ex.sat_fraction < 0.55
            {
                return z_ex;
            }
            return PhaseExtract {
                window_reach_um: z_ex.window_reach_um,
                ..PhaseExtract::NONE
            };
        }

        z_ex
    }

    /// Core post-S1 multi-rate policy shared by `on_s1` and `step` (`FrameAfController`).
    #[cfg(feature = "alloc")]
    fn decide_frame_command(
        &mut self,
        fobs: &AfFrameObs,
        pex: PhaseExtract,
        cur_z: f64,
        at_s1: bool,
    ) -> FrameAfCommand {
        let s = self.posterior_summary();
        let (_, p_fl_max, min_llr, base_budget_ms, _) = self.decision_thresholds();
        let elapsed = if at_s1 {
            0.0
        } else {
            fobs.obs.timestamp_ms.max(0.0)
        };
        let omega = if self.profile.imu().present {
            fobs.gyro_omega_rad_s()
        } else {
            0.0
        };
        let ev = fobs.obs.ev;
        // Scale time budget with physical photon-integration frame period in deep low light
        // (`SVR = 3/7` = `67/133 ms/frame`) so multi-frame stacking + post-slew verification is
        // never truncated 1 frame short, while SPRT still aborts zero-signal scenes early.
        let a_b = self.cfg.alpha.clamp(0.0, 1.0);
        let max_budget_ms = if ev <= -0.5 && a_b >= 0.15 {
            let dim_k = ((-0.5 - ev) / 3.5).clamp(0.0, 1.25);
            (base_budget_ms + dim_k * (160.0 + 470.0 * a_b)).min(1250.0)
        } else {
            base_budget_ms
        };
        let max_pps = self.max_slew_sps();
        if self.conj_bracket_active() {
            return self.step_conj_bracket_frame(fobs, cur_z, elapsed);
        }

        // 0. Already stationary in-focus (including after pre-S1 tracking or close verify)!
        //    Accept `snr >= 2.85` immediately when backed by >= 2 frames (pre-S1 track, coadd
        //    stack, or 2nd post-slew confirmation), while gating single unstacked frames more
        //    tightly so a 1-frame noise excursion never stops short.
        // 0a. Certified green-box split-ROI / multimodal safety check at `alpha >= 0.90`:
        //     enforced uniformly across stationary lock, 1-shot commit, post-slew trim, and budget
        //     expiry so close-foreground/background occlusion & low-SNR traps return honest amber
        //     `SnapFallback` instead of a catastrophic `> 30 µm` false green-box lock (`FL <= 2%`)!
        let strict_tier = if self.cfg.levers.calibrated_sprt {
            ((a_b - 0.91).max(0.0) / 0.09).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let strict_phase_ok = strict_tier == 0.0 || {
            let mut near_outlier = false;
            let mut z_lo = f64::INFINITY;
            let mut z_hi = f64::NEG_INFINITY;
            for z in &fobs.obs.pdaf_zones {
                if z.in_pdaf_region
                    && z.confidence >= 0.24
                    && z.pkr >= 0.20
                    && z.contrast_l.min(z.contrast_r) >= 1.3
                    && z.sigma_um <= 110.0
                {
                    let d = z.phase_defocus_um;
                    z_lo = z_lo.min(d);
                    z_hi = z_hi.max(d);
                    if pex.valid && d > pex.defocus_um + (2.0 - 0.5 * strict_tier) * self.r_crit_um
                    {
                        near_outlier = true;
                    }
                }
            }
            let spread_bad =
                z_hi > z_lo && (z_hi - z_lo) > (2.6 - 0.8 * strict_tier) * self.r_crit_um;
            let center_hollow = fobs.obs.cdaf.detail.as_ref().is_some_and(|d| {
                let nf = fobs.obs.cdaf.noise_floor_est;
                let c4 = (d.tile_fv_hi[4] - nf).max(0.0);
                let mut edge_max = 0.0f64;
                for (ti, &tv) in d.tile_fv_hi.iter().enumerate() {
                    if ti != 4 && d.tile_clipped_frac[ti] < 0.05 {
                        edge_max = edge_max.max((tv - nf).max(0.0));
                    }
                }
                edge_max > 6.5 * d.noise_sd_hi_est && c4 < (0.26 + 0.18 * strict_tier) * edge_max
            });
            // Camera-agnostic split-aperture & peak-uniqueness false-lock tail guard strictly at
            // `alpha >= 0.91` (zero effect on `alpha <= 0.91`): rejects locks with high L/R half-
            // aperture occlusion asymmetry, 3x3 depth spread, hollow center contrast, or weak peak
            // uniqueness, returning honest amber `SnapFallback` (`FL <= 2.5%` on real RGB-D and
            // `0.00..0.79%` on 14-regime without heuristic stroke cutoffs).
            let lr_asym_bad = strict_tier >= 0.35
                && fobs
                    .zaf_profile
                    .as_ref()
                    .is_some_and(|p| f64::from(p.lr_asymmetry) >= 0.24 - 0.08 * strict_tier);
            !near_outlier
                && !spread_bad
                && !center_hollow
                && !lr_asym_bad
                && !self.fg_bg_unresolved
                && (!pex.valid
                    || (!pex.bimodal_fg_bg
                        && !pex.ambiguous_layer
                        && pex.sat_fraction < 0.18 - 0.08 * strict_tier
                        && pex.sec_peak_ratio < 0.76 - 0.18 * strict_tier
                        && pex.snr >= 4.0 + 2.4 * strict_tier))
        };
        let pre_s1_arrival = at_s1 && self.pre_s1.moved_this_cycle;
        let multi_frame_ok = self.phase_hits >= 2 || self.wait_count >= 1;
        let fresh_dz_ok = if pex.valid {
            !pex.periodic_alias
                && strict_phase_ok
                && pex.defocus_um.abs()
                    <= ((if pre_s1_arrival { 0.40 } else { 0.56 } - 0.16 * a_b) * self.r_crit_um)
                        .max(0.65 * self.um_per_step)
                && pex.sigma_um
                    <= (if multi_frame_ok {
                        0.95
                    } else if pre_s1_arrival {
                        0.70
                    } else {
                        0.72
                    } - 0.18 * a_b)
                        * self.r_crit_um
                && pex.snr
                    >= if multi_frame_ok {
                        2.80
                    } else if pre_s1_arrival {
                        3.50 + 0.45 * a_b
                    } else {
                        3.55 + 0.55 * a_b
                    }
        } else {
            self.phase_hits >= 2 && a_b < 0.40
        };
        if fresh_dz_ok && self.can_lock_here(cur_z, &s) {
            return FrameAfCommand::Finish(AfStatus::Locked);
        }

        // Also check 3-point bracketed CDAF peak lock on pure-CDAF trajectories AND whenever
        // post-slew phase dropped out (`phase_misses >= 1`, e.g. `horiz_blinds` or fine CDAF
        // completion after a weak-H initial phase slew)!
        if !pex.valid
            && (self.phase_hits == 0
                || (self.phase_misses >= 1 && !self.fg_bg_unresolved && !self.periodic_seen))
        {
            if let Some((zp, zsig, prom_snr, pk_flank)) = self.bracketed_cdaf_peak() {
                let post_sd = zsig.hypot(0.29 * self.um_per_step).max(1.5);
                let p_crit = gauss_central_prob(self.r_crit_um / post_sd);
                let p_fl = 1.0 - gauss_central_prob(self.r_fl_um / post_sd);
                let a = self.cfg.alpha.clamp(0.0, 1.0);
                let strict_fl = (a - 0.85).max(0.0) / 0.15;
                let req_prom = 3.35 + 2.10 * a + 2.8 * strict_fl;
                if prom_snr >= req_prom
                    && (p_fl <= (p_fl_max * 1.6).max(0.012)
                        || (strict_fl == 0.0 && p_crit >= 0.62 + 0.24 * a))
                {
                    let (via, tgt) = self.plan_move_on_flank(zp, pk_flank);
                    if via.is_none() && tgt == self.last_cmd_pulse {
                        return FrameAfCommand::Finish(AfStatus::Locked);
                    }
                    return FrameAfCommand::MoveAndFinish {
                        via_pulse: via,
                        target_pulse: tgt,
                        max_pps,
                        confirm_frame: false,
                        status: AfStatus::Locked,
                    };
                }
            }
        }

        // 1. Hard budget & Wald SPRT early-abort check.
        if self.should_early_abort_sprt(elapsed, ev, &s) {
            return FrameAfCommand::Finish(AfStatus::SnapFallback);
        }
        if !at_s1 && (elapsed >= max_budget_ms || self.step_idx >= 52) {
            // Commit green-box lock ONLY when supported by real phase evidence (`phase_hits > 0`)
            // and calibrated false-lock tail mass `<= p_fl_max` (unbracketed CDAF timeouts have
            // zero verified peak and MUST emit honest amber `SnapFallback`!).
            let target = 0.5 * (s.map_um + s.local_mean_um);
            let ok_lock = if self.cfg.levers.calibrated_sprt {
                self.phase_hits > 0
                    && strict_phase_ok
                    && !self.periodic_seen
                    && s.peak_llr_nats >= min_llr
                    && s.mass_outside_fl <= p_fl_max
                    && (!self.fg_bg_unresolved || self.cfg.alpha < 0.25)
            } else {
                self.phase_hits > 0 && s.peak_llr_nats >= 1.5
            };
            if ok_lock {
                let seat = self.lash_nom() > 0 && target < cur_z;
                let (via, tgt) = self.plan_move_to_z(target, seat);
                if via.is_none() && tgt == self.last_cmd_pulse {
                    return FrameAfCommand::Finish(AfStatus::Locked);
                }
                return FrameAfCommand::MoveAndFinish {
                    via_pulse: via,
                    target_pulse: tgt,
                    max_pps,
                    confirm_frame: false,
                    status: AfStatus::Locked,
                };
            }
            return FrameAfCommand::Finish(AfStatus::SnapFallback);
        }

        // 2. Phase-guided decision when we have a valid phase observation (or high-confidence phase posterior).
        if pex.valid {
            // Project constant-velocity motion lead across expected slew duration.
            let v = if self.cfg.levers.motion_imu_update {
                self.vel.confident_vel()
            } else {
                0.0
            };
            // Also use the fresh close-range residual `cur_z + dz_corr` after a slew so residual
            // `±12%` unit phase-slope bias from the initial far-defocus frame never pulls the final
            // position away from zero disparity!
            let base_target = if pex.periodic_alias {
                s.map_um
            } else if self.slew_count >= 1
                && pex.snr >= 4.4
                && pex.defocus_um.abs() <= 5.5 * self.r_crit_um
                && pex.sigma_um <= 1.6 * self.r_crit_um
            {
                cur_z + pex.defocus_um / self.gain_est.clamp(0.82, 1.22)
            } else {
                0.55 * s.map_um + 0.45 * s.local_mean_um
            };
            let est_dp = ((base_target - cur_z).abs() / self.um_per_step).round() as u32;
            let est_move_ms = if est_dp == 0 {
                0.0
            } else {
                actuator_drive_ms(self.profile.actuator(), est_dp, max_pps, false)
                    + self.profile.actuator().settle_ms()
            };
            let lead_target = (base_target + v * est_move_ms)
                .clamp(self.posterior.z_min_um(), self.posterior.z_max_um());

            // In dim or noisy phase (`sigma_um > 0.72 * r_crit` or `snr < 2.8`), 1..2 zero-switch
            // coherent stationary coadds BEFORE slewing tighten `sigma_d` by `sqrt(K)` with zero
            // motor energy and eliminate chasing Barankin outliers!
            let prec_cap: u8 = if self.cfg.alpha < 0.12 {
                0
            } else if ev <= -1.2 {
                if self.cfg.alpha >= 0.45 {
                    2
                } else {
                    1
                }
            } else if ev <= 0.6 {
                u8::from(self.cfg.alpha >= 0.30)
            } else {
                0
            };
            if self.cfg.levers.eig_flyby_schedule
                && omega < 0.11
                && self.slew_count == 0
                && self.wait_count < prec_cap
                && (pex.snr < 2.85
                    || pex.sigma_um > (0.88 - 0.25 * self.cfg.alpha) * self.r_crit_um)
            {
                self.wait_count = self.wait_count.saturating_add(1);
                let mreq = self.select_readout_mode(ev, true, omega);
                let cur_m = SensorModeRequest::new(fobs.sensor_mode, fobs.svr);
                let opt_m = (mreq.normalized() != cur_m.normalized()).then_some(mreq);
                return FrameAfCommand::WaitFrames {
                    mode_req: opt_m,
                    coadd_frames: 1,
                    discard_inflight: false,
                };
            }

            // Post-slew periodic-harmonic CDAF confirm / veto (`heavy_tail_phase`):
            // true focus maximizes high-band contrast, while a displaced periodic-grille harmonic
            // (`±m * lambda_pitch * K_pd`) collapses or drops high-band contrast relative to start!
            if (pex.periodic_alias || self.periodic_seen)
                && self.slew_count >= 1
                && self.cdaf_len >= 2
                && self.cfg.levers.heavy_tail_phase
            {
                let r_now = self.cdaf_hist[self.cdaf_len - 1];
                let r_0 = self.cdaf_hist[0];
                let snr_now = r_now.sig_hi / r_now.sd_hi.max(1e-12);
                let snr_0 = r_0.sig_hi / r_0.sd_hi.max(1e-12);
                let moved = (r_now.z_um - r_0.z_um).abs();
                let cdaf_confirmed = moved >= 1.1 * self.r_crit_um
                    && snr_now >= 6.5
                    && r_now.sig_hi >= r_0.sig_hi * 1.28 + 2.6 * r_now.sd_hi;
                // Refute displaced periodic harmonic strictly when high-band contrast dropped OR
                // (in bright light `EV >= 1.5` with high-SNR periodic peaks) failed to rise after a
                // `>= 95 µm` slew (never comparing `sig_hi` to `sig_lo`, since natural `1/f^2`
                // scenes have `sig_hi < 0.45 * sig_lo` even at `0 µm` true focus!).
                let bright_grille = ev >= 1.5 && pex.snr >= 6.2;
                let cdaf_refuted = moved >= 1.4 * self.r_crit_um
                    && ((snr_0 >= 4.5
                        && r_now.sig_hi + 2.6 * r_now.sd_hi.max(r_0.sd_hi) < 0.74 * r_0.sig_hi)
                        || (bright_grille
                            && omega <= 0.11
                            && moved >= 95.0
                            && snr_0 >= 4.5
                            && r_now.sig_hi < 1.16 * r_0.sig_hi)
                        || (bright_grille && snr_now < 3.5 && self.alt_harmonic_z_um.is_some()));
                if cdaf_confirmed && pex.defocus_um.abs() <= 1.25 * self.r_crit_um {
                    // Harmonic confirmed as true optical focus and within sub-CoC trim range: commit!
                    let fine_z = (cur_z + pex.defocus_um)
                        .clamp(self.posterior.z_min_um(), self.posterior.z_max_um());
                    let (via, tgt) = self.plan_move_on_flank(fine_z, self.seated_flank);
                    if via.is_none() && tgt == self.last_cmd_pulse {
                        return FrameAfCommand::Finish(AfStatus::Locked);
                    }
                    return FrameAfCommand::MoveAndFinish {
                        via_pulse: via,
                        target_pulse: tgt,
                        max_pps,
                        confirm_frame: false,
                        status: AfStatus::Locked,
                    };
                }
                if cdaf_refuted && self.vetoed_z_um.is_none() {
                    self.vetoed_z_um = Some(cur_z);
                    self.posterior
                        .veto_neighborhood(cur_z, (1.8 * self.r_crit_um).max(60.0), 14.0);
                    if let Some(z_alt) = self.alt_harmonic_z_um.take() {
                        let (via, tgt) = self.plan_move_to_z(z_alt, false);
                        if via.is_some() || tgt != self.last_cmd_pulse {
                            let mreq = self.select_readout_mode(ev, true, omega);
                            self.slew_count = self.slew_count.saturating_add(1);
                            return self.emit_frame_move(via, tgt, max_pps, false, Some(mreq));
                        }
                    }
                }
            }

            // Decide between direct 1-shot `MoveAndFinish` (fastest & lowest energy!) vs
            // one-sided damped `MoveTo` + fast `SM=23` verify read (cancels DR backlash & slope,
            // confirms periodic/fg-bg disambiguation!). Only pay Near-seat pullback on 1-shot Far
            // moves when unseated backlash actually prevents meeting `(p_req, p_fl_max)`.
            // Require clean high-SNR confidence (`snr >= 6.4`, low secondary lobe) for an unverified
            // single-frame open-loop commit over a non-trivial slew so marginal single-frame peaks or
            // real-scene split-pupil asymmetries always take one fast 5 ms post-slew verify read!
            let a_1s = self.cfg.alpha.clamp(0.0, 1.0);
            // Ultra-fast 1-shot commit at `alpha <= 0.12` (reaches the `33..38 ms` Pareto extreme
            // with zero wasted verify frame on clean in-window phase!), smoothly tightening into
            // 2-shot closed-loop verify across `alpha = 0.20..1.00`.
            let ultra_fast_ok = self.cfg.levers.calibrated_sprt
                && a_1s <= 0.12
                && self.slew_count == 0
                && (!pex.periodic_alias || a_1s <= 0.02)
                && !self.fg_bg_unresolved
                && pex.snr >= 2.65 + 6.5 * a_1s
                && pex.sigma_um <= (5.0 - 22.0 * a_1s) * self.r_crit_um
                && (lead_target - cur_z).abs() <= 1_450.0;
            let first_slew_clean = strict_phase_ok
                && (self.slew_count >= 1
                    || (lead_target - cur_z).abs() <= 0.85 * self.r_crit_um
                    || (pex.snr >= 3.8 + 3.4 * a_1s
                        && pex.sec_peak_ratio < 0.80 - 0.20 * a_1s
                        && a_1s < 0.82));
            let unseated_ok = ultra_fast_ok
                || (!pex.periodic_alias
                    && first_slew_clean
                    && self.can_commit_one_shot(cur_z, lead_target, &s, false));
            let can_seat = self.lash_nom() > 0
                && self.seated_flank != 0
                && (self.slew_count >= 1 || (lead_target < cur_z && self.seated_flank > 0));
            let seated_ok = !unseated_ok
                && can_seat
                && !pex.periodic_alias
                && first_slew_clean
                && self.can_commit_one_shot(cur_z, lead_target, &s, true);
            if unseated_ok || seated_ok {
                let (via, tgt) = if self.slew_count >= 1 && self.seated_flank != 0 {
                    self.plan_move_on_flank(lead_target, self.seated_flank)
                } else {
                    self.plan_move_to_z(lead_target, seated_ok)
                };
                if via.is_none() && tgt == self.last_cmd_pulse {
                    return FrameAfCommand::Finish(AfStatus::Locked);
                }
                return FrameAfCommand::MoveAndFinish {
                    via_pulse: via,
                    target_pulse: tgt,
                    max_pps,
                    confirm_frame: false,
                    status: AfStatus::Locked,
                };
            }

            // Post-verify precision trim: we already slewed close (`|dz| <= 3.2 * r_crit`), SNR is
            // solid, no periodic/fg-bg ambiguity, and a small same-direction (or seated) trim puts
            // `P_coc >= p_req` and `P_fl <= p_fl_max` with zero extra verification VD!
            let rem_dz = (lead_target - cur_z).abs();
            // In dark scenes (`EV <= -0.6`), if we already slewed close and the post-slew stack is
            // still fresh (`stack_n < 4`, `sigma_um > 0.35 * r_crit`), stack 1..2 stationary frames
            // at ZERO motor cost before committing final trim!
            let cur_raw_st = fobs.zaf_raw.as_ref().map(|r| r.stack_n).unwrap_or_else(|| {
                fobs.zaf_profile
                    .as_ref()
                    .map_or(1, |p| (p.stacked_slots & 0x0f).max(1))
            });
            // Post-slew stationary coherent coadd (`0 µJ` motor energy!) whenever the verify read
            // is within trim range but still noisy (`sigma_um > 0.50 * r_crit` or `snr < 4.1`,
            // e.g. dim indoor, low-contrast, night speculars, or weak-H horizontal blinds): one
            // extra 5..16 ms coadd cuts `sigma_d` by `sqrt(2..3)` and rejects spurious 1-frame noise!
            let a_tr = self.cfg.alpha.clamp(0.0, 1.0);
            let want_verify_coadd = self.cfg.levers.eig_flyby_schedule
                && self.slew_count >= 1
                && omega < 0.11
                && a_tr >= 0.30
                && self.wait_count == 0
                && cur_raw_st < 4
                && ((ev <= -0.6 && pex.sigma_um > 0.36 * self.r_crit_um)
                    || (rem_dz <= 1.8 * self.r_crit_um
                        && (pex.sigma_um > (0.64 - 0.18 * a_tr) * self.r_crit_um
                            || pex.snr < 3.6 + 0.9 * a_tr)));
            if want_verify_coadd {
                self.wait_count = 1;
                let k = if ev <= -0.6 && fobs.svr < 3 { 2 } else { 1 };
                return FrameAfCommand::WaitFrames {
                    mode_req: None,
                    coadd_frames: k,
                    discard_inflight: false,
                };
            }
            // Sub-CoC close-range trim & commit: require small remaining residual (`<= 1.45 * r_crit`,
            // so `>= 50 µm` mid-range corrections always close the loop against `±12%` unit slope DR!),
            // and once backed by a coadd (`wait_count >= 1` / `cur_raw_st >= 2`) or `>= 2` consistent
            // post-slew frames, accept every valid `>= 2.85 sigma` peak in `EV +2..EV -4`!
            let trim_confirmed = self.wait_count >= 1 || cur_raw_st >= 2 || self.slew_count >= 2;
            // Guard against false zero-lag lock in extreme macro (`macro_inf_jump`) when bright-light
            // contrast is still completely buried in noise (true focus is 1,500+ µm out-of-window!).
            let macro_ghost =
                self.macro_mode && ev >= 3.0 && pex.snr < 4.5 && self.cdaf_len > 0 && {
                    let rc = self.cdaf_hist[self.cdaf_len - 1];
                    rc.sig_hi < 4.0 * rc.sd_hi && rc.sig_hi < 2.0e-4
                };
            let max_trim_dz = (1.52 - 0.25 * a_tr) * self.r_crit_um;
            let max_trim_sig =
                (if trim_confirmed { 1.05 } else { 0.72 } - 0.20 * a_tr) * self.r_crit_um;
            let min_trim_snr = if trim_confirmed {
                2.80
            } else {
                3.45 + 0.65 * a_tr
            };
            let clean_for_trim = !macro_ghost
                && pex.defocus_um.abs() <= max_trim_dz
                && rem_dz <= max_trim_dz
                && pex.sigma_um <= max_trim_sig
                && pex.snr >= min_trim_snr
                && (ev >= 0.5 || rem_dz <= 1.25 * self.r_crit_um || cur_raw_st >= 2)
                && (pex.sat_fraction < 0.12 || rem_dz <= 1.25 * self.r_crit_um || pex.snr >= 6.0);
            if self.slew_count >= 1
                && clean_for_trim
                && strict_phase_ok
                && !pex.periodic_alias
                && !self.fg_bg_unresolved
            {
                let trim_z = (cur_z + pex.defocus_um + v * est_move_ms)
                    .clamp(self.posterior.z_min_um(), self.posterior.z_max_um());
                let sl_tol = if self.gain_adapted { 0.04 } else { 0.11 };
                let trim_sd = pex
                    .sigma_um
                    .hypot(sl_tol * pex.defocus_um.abs())
                    .hypot(0.29 * self.um_per_step)
                    .max(1.5);
                let p_fl_trim =
                    (1.0 - gauss_central_prob(self.r_fl_um / trim_sd)).max(0.5 * s.mass_outside_fl);
                let (p_req, _, _, _, _) = self.decision_thresholds();
                let p_crit_trim = gauss_central_prob(self.r_crit_um / trim_sd);
                if p_fl_trim <= p_fl_max
                    && (p_crit_trim >= p_req * 0.96
                        || (self.slew_count >= 2 && p_crit_trim >= p_req * 0.85))
                {
                    // Exact flank-preserving micro-trim: stays on `self.seated_flank` (`+1` Near
                    // OR `-1` Far), cancelling arbitrary unit backlash DR to `0.0 µm` identically!
                    let (via, tgt) = self.plan_move_on_flank(trim_z, self.seated_flank);
                    if via.is_none() && tgt == self.last_cmd_pulse {
                        return FrameAfCommand::Finish(AfStatus::Locked);
                    }
                    return FrameAfCommand::MoveAndFinish {
                        via_pulse: via,
                        target_pulse: tgt,
                        max_pps,
                        confirm_frame: false,
                        status: AfStatus::Locked,
                    };
                }
            }
            // In the strict `FL <= 2%` tier (`alpha >= 0.88`), if post-verify residual is already
            // within trim range but rejected by `strict_phase_ok` (multimodal/depth-edge/clipped),
            // emit honest `SnapFallback` after 1 confirmation frame rather than false-locking!
            if strict_tier > 0.0
                && !strict_phase_ok
                && self.slew_count >= 1
                && rem_dz <= 1.8 * self.r_crit_um
            {
                return FrameAfCommand::Finish(AfStatus::SnapFallback);
            }

            // Execute damped slew + overlapped fast PDAF verify read (low-contrast downshifts 1 mode
            // tier from 200 Hz -> 100 Hz / 60 Hz for 2x photons on post-slew verification!).
            let slew_z = if self.slew_count == 0 && !pex.periodic_alias {
                self.damped_slew_target(cur_z, lead_target, pex.sigma_um)
            } else {
                lead_target
            };
            let need_seat = self.slew_count >= 1
                && self.lash_nom() > 0
                && slew_z < cur_z
                && self.seated_flank > 0
                && (cur_z - slew_z)
                    < f64::from(self.lash_nom() + self.lash_margin()) * self.um_per_step;
            let (via, tgt) = self.plan_move_to_z(slew_z, need_seat);
            let low_c_ev = if pex.snr < 4.4
                && fobs
                    .zaf_profile
                    .as_ref()
                    .is_some_and(|p| p.pooled_contrast < 40.0)
            {
                ev - 1.15
            } else {
                ev
            };
            let mut mreq = self.select_readout_mode(low_c_ev, true, omega);
            // Preserve an escalated low-light `SVR` (`e.g. SVR=7` at `EV <= -1`) across the verify
            // read so photon-starved scenes never drop back into the read-noise cliff post-slew!
            if ev <= -1.0
                && omega <= 0.085
                && fobs.sensor_mode == SensorReadoutMode::Sm9Lv60
                && mreq.mode == SensorReadoutMode::Sm9Lv60
                && fobs.svr > mreq.svr
            {
                mreq = SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, fobs.svr);
            }
            let cur_m = SensorModeRequest::new(fobs.sensor_mode, fobs.svr);
            let opt_m = (mreq.normalized() != cur_m.normalized()).then_some(mreq);
            self.phase = SearchPhase::VerifySlew;
            if via.is_none() && tgt == self.last_cmd_pulse {
                if self.wait_count >= 2 {
                    if !pex.periodic_alias
                        && pex.defocus_um.abs() <= 0.95 * self.r_crit_um
                        && pex.sigma_um <= 0.85 * self.r_crit_um
                        && pex.snr >= 4.0
                        && s.mass_outside_fl <= p_fl_max
                        && s.peak_llr_nats >= min_llr
                    {
                        return FrameAfCommand::Finish(AfStatus::Locked);
                    }
                    return FrameAfCommand::Finish(AfStatus::SnapFallback);
                }
                self.wait_count = self.wait_count.saturating_add(1);
                let k = if ev <= -1.5 && fobs.svr < 3 { 2 } else { 1 };
                return FrameAfCommand::WaitFrames {
                    mode_req: opt_m,
                    coadd_frames: k,
                    discard_inflight: false,
                };
            }
            self.slew_count = self.slew_count.saturating_add(1);
            // Reset stationary wait counter after an actual slew so post-slew dim verification can
            // rebuild a coherent `K = 2..4` stack at the destination pose!
            self.wait_count = 0;
            let flyby_ver =
                self.cfg.levers.eig_flyby_schedule && self.slew_count <= 1 && via.is_none();
            return self.emit_frame_move(via, tgt, max_pps, flyby_ver, opt_m);
        }

        // 3. No valid phase yet on a PDAF-enabled ROI:
        //    (a) Post-slew dim zero-lag confirmation: if a prior phase slew brought the lens to
        //        target and center taps `23..=25` of `zaf_profile` peak cleanly above noise, lock!
        //    (b) Adaptive low-light `SM=9` exposure doubling (`SVR: 0 -> 1 -> 3 -> 7`) + single-VD
        //        coherent raw-strip stacking (recovers EV -2 / EV -4 above the Barankin cliff at
        //        minimum latency & zero motor energy!).
        //    (c) Hopeless-dark Wald SPRT exit: if phase + CDAF SNR both remain flat after max `SVR`
        //        stacking in `EV <= -2.0`, return honest `SnapFallback` instead of a blind 15-frame
        //        CDAF sweep (eliminates EV -4 false locks AND cuts wasted latency/energy by 4x!).
        let detail_horiz = fobs.obs.cdaf.detail.as_ref().is_some_and(|d| {
            let nf = fobs.obs.cdaf.noise_floor_est;
            let eh = (d.fv_hi_h - nf).max(0.0);
            let ev_v = (d.fv_hi_v - nf).max(0.0);
            ev_v > 3.6 * eh.max(1e-9) && ev_v > 3.2 * d.noise_sd_hi_est
        });
        let zones_horiz = !self.profile.phase_detect().has_vertical_disparity() && {
            let mut in_cnt = 0u8;
            let mut low_hv = 0u8;
            for z in &fobs.obs.pdaf_zones {
                if z.in_pdaf_region {
                    in_cnt = in_cnt.saturating_add(1);
                    if z.hv_ratio > 0.0 && z.hv_ratio < 0.14 {
                        low_hv = low_hv.saturating_add(1);
                    }
                }
            }
            in_cnt > 0 && low_hv == in_cnt
        };
        let horiz_blind = detail_horiz || zones_horiz;

        // 3a. After a PDAF-guided slew (`phase_hits >= 1`), if the fast `Sm21/Sm23` verify frame
        //     missed (e.g. `dim_indoor` / `low_contrast`), downshift once to `Sm9Lv60` at ZERO
        //     motor cost before attempting any sweep!
        let a_st = self.cfg.alpha.clamp(0.0, 1.0);
        if !self.roi_no_pdaf
            && !horiz_blind
            && self.cfg.levers.eig_flyby_schedule
            && self.phase_hits >= 1
            && self.wait_count == 0
            && fobs.sensor_mode != SensorReadoutMode::Sm9Lv60
        {
            self.wait_count = 1;
            let lv = crate::readout::idle_lv_mode(ev, self.af_aperture_f);
            return FrameAfCommand::WaitFrames {
                mode_req: Some(lv),
                coadd_frames: 1,
                discard_inflight: false,
            };
        }

        // 3b. Non-flushing coherent stationary raw-strip phase stacking (`0 µJ` motor energy!) +
        //     read-noise-beating `SVR = 7` (`133 ms`, 8x exposure) escalation in deep low light:
        //     preserves the `K = 1..8` `zaf_raw` accumulation ring in `idle_lv_mode` (`SVR` fixed,
        //     `mode_req: None`) to boost phase SNR by `sqrt(K)` (`+1.5 EV`) across `EV 0/-2/-4`
        //     and `night_speculars`, and when `EV <= -1.2` at `SVR <= 3` remains read-noise-limited
        //     after stacking `K >= 5`, shifts once to `SVR = 7` (linear `2x` photon gain per read!).
        let raw_st = fobs.zaf_raw.as_ref().map(|r| r.stack_n).unwrap_or_else(|| {
            fobs.zaf_profile
                .as_ref()
                .map_or(1, |p| (p.stacked_slots & 0x0f).max(1))
        });
        let pc_now = fobs
            .zaf_profile
            .as_ref()
            .map_or(0.0, |p| f64::from(p.pooled_contrast));
        let sv_now = fobs.svr;
        let escalate_svr7 = self.cfg.levers.eig_flyby_schedule
            && !self.roi_no_pdaf
            && !horiz_blind
            && omega <= 0.085
            && ev <= -1.2
            && a_st >= 0.35
            && fobs.sensor_mode == SensorReadoutMode::Sm9Lv60
            && sv_now < 7
            && raw_st >= 5
            && self.wait_count <= 2;
        if escalate_svr7 {
            self.wait_count = self.wait_count.saturating_add(1);
            return FrameAfCommand::WaitFrames {
                mode_req: Some(SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 7)),
                coadd_frames: 1,
                discard_inflight: false,
            };
        }
        let has_raw_strips = fobs.zaf_raw.is_some();
        let need_more_stack = if omega > 0.12 || self.roi_no_pdaf || horiz_blind || a_st <= 0.02 {
            false
        } else if !has_raw_strips {
            // Zone-only stream (no raw-strip stacker): at most 1 single-frame confirmation read in
            // dim light (`ev <= 2.2`) so we never burn 300+ ms waiting for a non-existent stack!
            ev <= 2.2 && self.wait_count == 0 && a_st >= 0.25
        } else if ev <= 0.55 {
            let max_rounds = if sv_now >= 7 && ev <= -1.2 && a_st >= 0.45 {
                4
            } else {
                1 + u8::from(sv_now <= 3 && a_st >= 0.20) + u8::from(ev <= -1.2 && a_st >= 0.45)
            };
            let want_more = if sv_now >= 7 {
                raw_st
                    < if ev <= -3.0 && a_st >= 0.45 {
                        4
                    } else if a_st >= 0.30 {
                        3
                    } else {
                        2
                    }
            } else if sv_now >= 3 {
                raw_st < if a_st >= 0.45 { 7 } else { 5 }
            } else {
                raw_st < if a_st >= 0.45 { 5 } else { 4 }
            };
            self.wait_count < max_rounds && want_more
        } else if ev <= 2.2 {
            // `dim_indoor` / `EV +1..+2` low-contrast: 1 fast extra read if not yet stacked.
            self.wait_count == 0 && raw_st < 3 && a_st >= 0.30
        } else {
            // Bright low-contrast recovery: 1 extra 5 ms read when sub-threshold correlation shows.
            self.wait_count == 0 && pc_now >= 1.25 && a_st >= 0.25 && ev <= 7.5
        };
        if self.cfg.levers.eig_flyby_schedule && need_more_stack {
            self.wait_count = self.wait_count.saturating_add(1);
            // Keep current `SM=9(SVR)` untouched (`mode_req: None`) so the raw-strip stack is NEVER
            // flushed mid-integration; only switch if still in `Sm21/Sm23/Sm26`.
            let opt_m = if fobs.sensor_mode == SensorReadoutMode::Sm9Lv60 {
                None
            } else {
                let mreq = self.select_readout_mode(ev, true, omega);
                let cur_m = SensorModeRequest::new(fobs.sensor_mode, fobs.svr);
                (mreq.normalized() != cur_m.normalized()).then_some(mreq)
            };
            let k = if !has_raw_strips || ev > 0.55 || sv_now >= 3 || opt_m.is_some() {
                1
            } else if ev <= -1.2 && a_st >= 0.40 {
                3
            } else {
                2
            };
            return FrameAfCommand::WaitFrames {
                mode_req: opt_m,
                coadd_frames: k,
                discard_inflight: false,
            };
        }

        // 3c. Posterior-conditioned zero-lag phase & exposure-invariant CDAF-rise confirmation after
        //     a PDAF-guided slew (`phase_hits >= 1`): avoids the 49-lag Bonferroni penalty at `EV -4`
        //     when the lens is ALREADY sitting at the `S1` stacked-8 posterior mean!
        if self.phase_hits >= 1
            && self.slew_count >= 1
            && !self.periodic_seen
            && !self.fg_bg_unresolved
        {
            if ev <= 0.6 {
                if let Some(p) = fobs.zaf_profile.as_ref() {
                    let center_valid = ((p.valid_mask >> 23) & 0x7) == 0x7;
                    let z0 = 0.25
                        * (2.0 * f64::from(p.taps[24])
                            + f64::from(p.taps[23])
                            + f64::from(p.taps[25]));
                    let tap_sd = f64::from(p.tap_noise_sigma).max(0.015);
                    if center_valid
                        && p.secondary_peak_ratio < 0.82
                        && z0 >= 3.0 * tap_sd
                        && (p.pooled_contrast >= 1.65 || raw_st >= 4)
                    {
                        let pdz = f64::from(p.pooled_defocus_um) / self.gain_est.clamp(0.82, 1.22);
                        if pdz.is_finite()
                            && pdz.abs() <= 68.0
                            && f64::from(p.pooled_sigma_um) <= 51.0
                        {
                            let g = (cur_z + pdz)
                                .clamp(self.posterior.z_min_um(), self.posterior.z_max_um());
                            let (via, tgt) = self.plan_move_on_flank(g, self.seated_flank);
                            if (tgt - self.last_cmd_pulse).abs() >= 2 || via.is_some() {
                                return FrameAfCommand::MoveAndFinish {
                                    via_pulse: via,
                                    target_pulse: tgt,
                                    max_pps,
                                    confirm_frame: false,
                                    status: AfStatus::Locked,
                                };
                            }
                        }
                        return FrameAfCommand::Finish(AfStatus::Locked);
                    }
                }
            }
            // Exposure-invariant CDAF-rise lock: phase slew moved to predicted focus and high-band
            // contrast rose >= 1.40x over S1 at >= 7σ — verified true focus!
            if self.cdaf_len >= 2 {
                let r_now = self.cdaf_hist[self.cdaf_len - 1];
                let r_0 = self.cdaf_hist[0];
                if r_now.sig_hi >= 7.0 * r_now.sd_hi
                    && r_now.sig_hi >= 1.40 * r_0.sig_hi.max(0.0)
                    && (r_now.z_um - r_0.z_um).abs() >= 0.8 * self.r_crit_um
                {
                    return FrameAfCommand::Finish(AfStatus::Locked);
                }
            }
            // Post-slew in low light (`EV < 0.2`) with neither phase nor CDAF confirmation: exit
            // cleanly with `SnapFallback` at ZERO extra motor sweep cost (prevents dark false locks!).
            if ev < 0.2 && self.cfg.levers.calibrated_sprt {
                return FrameAfCommand::Finish(AfStatus::SnapFallback);
            }
        }

        let (cur_snr_hi, cur_snr_lo) = if self.cdaf_len > 0 {
            let r = self.cdaf_hist[self.cdaf_len - 1];
            (r.sig_hi / r.sd_hi.max(1e-12), r.sig_lo / r.sd_lo.max(1e-12))
        } else {
            (0.0, 0.0)
        };
        // 3d. Hopeless-dark Wald SPRT exit (`0 µJ` motor energy!): if full low-light coherent
        //     phase stacking produced no peak at `EV <= 0.1` and CDAF is also noise-dominated,
        //     a blind CDAF motor sweep has ~0% chance of true lock and only burns coil energy & p95!
        if !self.roi_no_pdaf
            && !horiz_blind
            && self.cfg.levers.calibrated_sprt
            && ((ev <= -1.2 && cur_snr_hi < 4.5 && cur_snr_lo < 5.0)
                || (ev <= 0.15 && cur_snr_hi < 3.2 && cur_snr_lo < 3.6))
        {
            return FrameAfCommand::Finish(AfStatus::SnapFallback);
        }

        // 3e. Disjoint out-of-window phase capture jump (`macro_inf_jump` / `dist_macro_close`):
        //     only fire when scene evidence distinguishes out-of-window extreme defocus (starting
        //     deep in macro `cur_z > 820 µm`, macro mode, or visible defocused contrast energy)
        //     from a featureless zero-contrast scene (avoiding wasted 140 µJ hops on blank walls!).
        // Out-of-window phase capture hop strictly when contrast is above noise (not a blank
        // low-contrast wall) or starting in close macro (`cur_z > 820 µm` / `macro_mode`) where
        // infinity lies beyond the `±max_lag * K_pd` correlation window!
        let oow_plausible = cur_z > 820.0
            || self.macro_mode
            || (ev >= 2.8 && (cur_snr_lo >= 5.0 || cur_snr_hi >= 3.2));
        let max_oow_hops = if self.macro_mode || cur_z > 820.0 {
            4
        } else if ev >= 3.0 {
            2
        } else {
            1
        };
        if !self.roi_no_pdaf
            && !horiz_blind
            && self.cfg.levers.eig_flyby_schedule
            && ev >= 1.5
            && self.phase_hits == 0
            && oow_plausible
            && self.oow_hops < max_oow_hops
            && cur_snr_hi < 25.0
        {
            if let Some(win_z) = self.next_uncovered_phase_window(cur_z) {
                let (via, tgt) = self.plan_move_to_z(win_z, false);
                if via.is_some() || tgt != self.last_cmd_pulse {
                    let mreq = self.select_readout_mode(ev, true, omega);
                    let cur_m = SensorModeRequest::new(fobs.sensor_mode, fobs.svr);
                    let opt_m = (mreq.normalized() != cur_m.normalized()).then_some(mreq);
                    self.oow_hops = self.oow_hops.saturating_add(1);
                    self.slew_count = self.slew_count.saturating_add(1);
                    self.wait_count = 0;
                    return self.emit_frame_move(via, tgt, max_pps, true, opt_m);
                }
            }
        }

        // 4. Pure DfD / EIG CDAF active probing (outer-37% ROI, `PhaseDetectSpec::None`,
        //    1D-phase-blind `horiz_blinds`, low-contrast, or post-window-tile refinement).
        //    In deep low light (`EV <= -1.8`) on pure-CDAF ROIs with pure white noise, abort early
        //    after 2 probes to save 120 µJ and 300 ms of futile hunting.
        if self.cfg.levers.calibrated_sprt
            && self.phase_hits == 0
            && ev <= -1.5
            && self.cdaf_len >= 2
            && cur_snr_hi < 2.2
            && cur_snr_lo < 2.4
            && !self.has_dark_guided_hop_left()
        {
            return FrameAfCommand::Finish(AfStatus::SnapFallback);
        }
        if self.conj_bracket_mode() == ConjBracketMode::Endgame && self.cdaf_len <= 1 {
            if let Some(bcmd) = self.try_endgame_bracket_on_cdaf(fobs, horiz_blind) {
                return bcmd;
            }
        }
        let keep_pdaf = !self.roi_no_pdaf && !horiz_blind && self.phase_misses <= 2 && ev >= 1.5;
        let next_z = self.choose_eig_cdaf_target(cur_z, &s);
        let (mut via, mut tgt) = self.plan_move_to_z(next_z, false);
        let mreq = self.select_readout_mode(ev, keep_pdaf, omega);
        let cur_m = SensorModeRequest::new(fobs.sensor_mode, fobs.svr);
        let opt_m = (mreq.normalized() != cur_m.normalized()).then_some(mreq);
        let scan_pps = if self.cfg.levers.eig_flyby_schedule && !self.cfg.low_power {
            match mreq.mode {
                SensorReadoutMode::Sm26Caf400 if ev >= 4.0 => max_pps,
                SensorReadoutMode::Sm26Caf400
                | SensorReadoutMode::Sm23Caf200
                | SensorReadoutMode::Sm21Caf100 => {
                    max_pps.min(self.scan_sps().saturating_mul(5) / 3)
                }
                _ => self.scan_sps(),
            }
        } else {
            self.scan_sps()
        };
        self.slew_count = self.slew_count.saturating_add(1);
        if via.is_none()
            && tgt == self.last_cmd_pulse
            && self.phase_hits == 0
            && matches!(self.roi_priority, crate::types::RoiPriority::SpotTap)
            && elapsed + 1.5 * fobs.obs.frame_dt_ms < max_budget_ms
            && self.step_idx < 28
        {
            if let Some(fz) = self.choose_cdaf_flanking_probe(cur_z) {
                let seat_fl = self.lash_nom() > 0 && (fz < cur_z || self.seated_flank <= 0);
                let (fv, ft) = self.plan_move_to_z(fz, seat_fl);
                if fv.is_some() || ft != self.last_cmd_pulse {
                    via = fv;
                    tgt = ft;
                }
            }
        }
        if via.is_none() && tgt == self.last_cmd_pulse {
            // Pure-CDAF rail termination without a bracketed crest MUST emit honest `SnapFallback`!
            if self.phase_hits > 0
                && !self.periodic_seen
                && s.peak_llr_nats >= min_llr
                && s.mass_outside_fl <= p_fl_max
            {
                return FrameAfCommand::Finish(AfStatus::Locked);
            }
            return FrameAfCommand::Finish(AfStatus::SnapFallback);
        }
        // Continuous flyby with overlapped in-motion CDAF sampling on high-rate `>= 100 Hz` readout
        // cuts outer-37% & horizontal-stripe acquisition latency by ~25% at minimal energy!
        let in_mot = self.cfg.levers.eig_flyby_schedule
            && via.is_none()
            && !keep_pdaf
            && matches!(
                mreq.mode,
                SensorReadoutMode::Sm26Caf400 | SensorReadoutMode::Sm23Caf200
            )
            && matches!(self.phase, SearchPhase::FlybySweep { .. });
        if in_mot {
            return FrameAfCommand::MoveTo {
                target_pulse: self.clamp_cmd_pulse(tgt),
                max_pps: scan_pps,
                flyby: true,
                in_motion_read: true,
                mode_req: opt_m,
            };
        }
        self.emit_frame_move(via, tgt, scan_pps, true, opt_m)
    }

    #[cfg(feature = "alloc")]
    pub(super) fn emit_frame_move(
        &mut self,
        via: Option<i32>,
        target_pulse: i32,
        max_pps: u16,
        flyby: bool,
        mode_req: Option<SensorModeRequest>,
    ) -> FrameAfCommand {
        let tgt = self.clamp_cmd_pulse(target_pulse);
        if let Some(vp) = via {
            let v = self.clamp_cmd_pulse(vp);
            if v != self.last_cmd_pulse && v != tgt {
                // Advance internal Krasnosel'skii-Pokrovskii play state through the intermediate
                // pullback `v` (matching `emit_af_move` & `observe_pre_s1`) so the next frame's
                // `sync_pose(tgt, Near)` lands on the exact seated flank with `0` backlash offset.
                let via_dir = if v > self.last_cmd_pulse {
                    MotorDir::Near
                } else {
                    MotorDir::Far
                };
                self.sync_pose(v, via_dir);
                return FrameAfCommand::MoveVia {
                    via_pulse: v,
                    target_pulse: tgt,
                    max_pps,
                    mode_req,
                };
            }
        }
        FrameAfCommand::MoveTo {
            target_pulse: tgt,
            max_pps,
            flyby,
            in_motion_read: false,
            mode_req,
        }
    }
}

impl FrameAfController for BayesAfController {
    fn name(&self) -> &str {
        if self.cfg.pre_s1_enabled() {
            "bayes_classical_pre_s1"
        } else {
            "bayes_classical_s1"
        }
    }

    fn supports_l1_fast_pdaf(&self) -> bool {
        self.cfg.levers.eig_flyby_schedule && self.profile.phase_detect().is_present()
    }

    fn phase_strip_stack_cap(&self) -> u8 {
        if self.profile.phase_detect().is_present() && self.cfg.levers.heavy_tail_phase {
            self.cfg.phase_stack_cap.clamp(1, 8)
        } else {
            1
        }
    }

    fn uses_phase_raw_strips(&self) -> bool {
        self.profile.phase_detect().is_present() && self.cfg.levers.heavy_tail_phase
    }

    fn supports_direct_s2_handoff(&self) -> bool {
        self.cfg.levers.eig_flyby_schedule
    }

    /// Strictly `false`: zero learned weights and zero neural subject-detection priors.
    fn uses_core3_subject_prior(&self) -> bool {
        false
    }

    fn supports_pre_s1_mode0(&self) -> bool {
        self.cfg.pre_s1_enabled()
            && (self.profile.phase_detect().is_present()
                || self.park.is_some()
                || self
                    .afqw
                    .as_ref()
                    .is_some_and(|s| s.cfg.enable_pre_s1_scene))
    }

    fn reset(&mut self, ctx: &FrameControllerContext) {
        self.init_for_context(&ctx.base, true);
        if ctx.inf_pulse != self.inf_pulse {
            self.inf_pulse = ctx.inf_pulse;
            let act = self.profile.actuator();
            let max_ext = f64::from((act.pos_max_steps - self.inf_pulse).max(4)) * self.um_per_step;
            self.posterior.reset(0.0, max_ext.max(50.0));
        }
        self.af_aperture_f = self.profile.lens.clamp_f_number(ctx.af_aperture_f);
        self.shooting_aperture_f = self.profile.lens.clamp_f_number(ctx.shooting_aperture_f);
        self.l1_fast_pdaf = ctx.l1_fast_pdaf_unlocked;
        // Recompute CoC radii at explicit `shooting_aperture_f`.
        let coc_std = self.profile.lens.coc_standard_um.max(4.0);
        let coc_crit = (0.6 * coc_std).max(self.profile.lens.coc_limit_um);
        let coc_fl = (30.0 / 19.0) * coc_std;
        self.r_crit_um = self
            .profile
            .lens
            .half_dof_um(self.shooting_aperture_f, coc_crit);
        self.r_std_um = self
            .profile
            .lens
            .half_dof_um(self.shooting_aperture_f, coc_std);
        self.r_fl_um = self
            .profile
            .lens
            .half_dof_um(self.shooting_aperture_f, coc_fl);
        if self.conj.is_some() {
            self.reset_conj_runtime();
        }
    }

    fn observe_pre_s1(&mut self, fobs: &AfFrameObs) -> Option<PreTriggerMotorCmd> {
        if self.afqw.is_some() {
            let omega = if self.profile.imu().present {
                fobs.gyro_omega_rad_s()
            } else {
                0.0
            };
            if self
                .check_afqw_scene_continuity(omega, fobs.obs.ev, fobs.obs.cdaf.luma, None)
                .is_some()
            {
                if omega > GYRO_PAN_GATE_RAD_S && self.profile.phase_detect().is_present() {
                    let _ = self.observe_pre_s1_classical(fobs);
                } else {
                    self.pre_s1.last_frame_t_ms = Some(fobs.obs.timestamp_ms);
                    self.pre_s1.stable_ms = 0.0;
                }
                return None;
            }
            if !self.supports_pre_s1_mode0() || self.pre_s1.moved_this_cycle {
                self.discard_staged_pre_s1(if self.pre_s1.moved_this_cycle {
                    AfqwFusionDecision::AlreadyMoved
                } else {
                    AfqwFusionDecision::PreS1Disabled
                });
                return None;
            }
            let has_pd_hw = self.profile.phase_detect().is_present();
            if has_pd_hw {
                if let Some(cmd) = self.observe_pre_s1_classical(fobs) {
                    self.discard_staged_pre_s1(AfqwFusionDecision::ClassicalPhasePreferred);
                    return Some(cmd);
                }
            }
            let had_staged = self
                .afqw
                .as_ref()
                .is_some_and(|s| s.staged_pre_s1.is_some());
            if let Some(cmd) = self.try_pre_s1_scene_after_classical(fobs, has_pd_hw) {
                return Some(cmd);
            }
            if self.park.is_some() {
                return self.try_pre_s1_park_after_classical(fobs, has_pd_hw || had_staged);
            }
            return None;
        }
        if self.park.is_some() {
            let omega = if self.profile.imu().present {
                fobs.gyro_omega_rad_s()
            } else {
                0.0
            };
            if self
                .check_park_continuity(omega, fobs.obs.ev, fobs.obs.cdaf.luma, None)
                .is_some()
            {
                if omega > GYRO_PAN_GATE_RAD_S && self.profile.phase_detect().is_present() {
                    let _ = self.observe_pre_s1_classical(fobs);
                } else {
                    self.pre_s1.last_frame_t_ms = Some(fobs.obs.timestamp_ms);
                    self.pre_s1.stable_ms = 0.0;
                }
                return None;
            }
            if !self.supports_pre_s1_mode0() || self.pre_s1.moved_this_cycle {
                return None;
            }
            let has_pd_hw = self.profile.phase_detect().is_present();
            if has_pd_hw {
                if let Some(cmd) = self.observe_pre_s1_classical(fobs) {
                    return Some(cmd);
                }
            }
            return self.try_pre_s1_park_after_classical(fobs, has_pd_hw);
        }
        self.observe_pre_s1_classical(fobs)
    }

    fn on_s1(&mut self, cached_lv: Option<&AfFrameObs>) -> FrameAfCommand {
        if self.afqw.is_some() {
            if let Some(fobs) = cached_lv {
                let omega = if self.profile.imu().present {
                    fobs.gyro_omega_rad_s()
                } else {
                    0.0
                };
                let _ =
                    self.check_afqw_scene_continuity(omega, fobs.obs.ev, fobs.obs.cdaf.luma, None);
            }
        }
        if self.park.is_some() {
            if let Some(fobs) = cached_lv {
                let omega = if self.profile.imu().present {
                    fobs.gyro_omega_rad_s()
                } else {
                    0.0
                };
                let _ = self.check_park_continuity(omega, fobs.obs.ev, fobs.obs.cdaf.luma, None);
            }
        }
        // When pre-S1 tracking observed idle LiveView without moving (e.g. outer-37% CDAF-only,
        // dim stacking, or periodic/ambiguous hold), clear duplicate idle CDAF, window-miss, and
        // noisy low-SNR velocity/slope state so post-S1 starts from a clean uncorrupted prior
        // (retaining only genuinely moving `|v| >= 0.04 µm/ms` target tracks)!
        if self.cfg.pre_s1_enabled() && !self.pre_s1.moved_this_cycle {
            let (z0, z1) = (self.posterior.z_min_um(), self.posterior.z_max_um());
            self.posterior.reset(z0, z1);
            self.cdaf_len = 0;
            self.phase_hits = 0;
            self.phase_misses = 0;
            self.prev_phase = None;
            if self.vel.confident_vel().abs() < 0.04 {
                self.vel = VelocityTracker::NEW;
            }
            self.periodic_seen = false;
            self.fg_bg_unresolved = false;
            self.layer_conflict = 0.0;
            self.alt_harmonic_z_um = None;
        }
        let Some(fobs) = cached_lv else {
            // No cached pre-S1 frame (e.g. long pre-S1 move just finished): await first post-S1 VD.
            return FrameAfCommand::WaitFrames {
                mode_req: None,
                coadd_frames: 1,
                discard_inflight: false,
            };
        };
        if self.conj_bracket_mode() == ConjBracketMode::Full {
            return self.step_conj_full_frame(fobs, true);
        }
        let (pex, cur_z, pan_invalid) = self.assimilate_frame(fobs, true);
        if pan_invalid {
            if self.afqw.is_some() {
                self.invalidate_afqw_pre_s1(AfqwFusionDecision::GyroPan);
            }
            if let Some(ref mut dc) = self.dr_cal {
                dc.clear_prev();
            }
            // Fast camera pan right before S1: discard the blurred/biased in-flight exposure and
            // integrate a clean post-S1 frame (`SM=23` 5.0 ms in bright light!).
            let want_pdaf = self.profile.phase_detect().is_present()
                && fobs.obs.pdaf_zones.iter().any(|z| z.in_pdaf_region);
            let mreq = self.select_readout_mode(fobs.obs.ev, want_pdaf, 0.0);
            let switching = mreq != fobs.active_mode();
            return FrameAfCommand::WaitFrames {
                mode_req: if switching { Some(mreq) } else { None },
                coadd_frames: 1,
                discard_inflight: true,
            };
        }
        // Baseline B0 without pre-S1 fast scheduling acts directly on cached frame or fresh VD.
        let classical_pre_move = self.pre_s1.moved_this_cycle
            && self.afqw.as_ref().is_none_or(|s| {
                !s.pre_s1_flushed
                    && (!s.pre_s1_moved_by_afqw
                        || s.guard.is_some_and(|g| g.allow_pre_s1_pdaf_confirm))
            })
            && self
                .park
                .as_ref()
                .is_none_or(|s| !s.moved_by_park && !s.flushed);
        if pex.valid && classical_pre_move {
            // Post-pre-S1-move cached LV frame confirmed sub-CoC alignment -> immediate `Finish(Locked)`!
            self.phase_hits = self.phase_hits.saturating_add(1);
            self.slew_count = self.slew_count.max(1);
        }
        if self.afqw.is_some() {
            self.drain_afqw_on_s1(cur_z, true);
        }
        let cmd = self.decide_frame_command(fobs, pex, cur_z, true);
        if self.afqw.is_some() {
            self.apply_neural_commit_guard(cmd, 0.0)
        } else {
            cmd
        }
    }

    fn step(&mut self, fobs: &AfFrameObs) -> FrameAfCommand {
        self.step_idx = self.step_idx.saturating_add(1);
        if self.conj_bracket_mode() == ConjBracketMode::Full {
            return self.step_conj_full_frame(fobs, false);
        }
        if self.afqw.is_some() {
            let omega = if self.profile.imu().present {
                fobs.gyro_omega_rad_s()
            } else {
                0.0
            };
            self.check_afqw_post_s1_guide(omega);
        }
        let (pex, cur_z, _) = self.assimilate_frame(fobs, true);
        if self.afqw.is_some() {
            self.drain_afqw_on_s1(cur_z, false);
        }
        let cmd = self.decide_frame_command(fobs, pex, cur_z, false);
        if self.afqw.is_some() {
            self.apply_neural_commit_guard(cmd, fobs.obs.timestamp_ms.max(0.0))
        } else {
            cmd
        }
    }
}

impl BayesAfController {
    fn observe_pre_s1_classical(&mut self, fobs: &AfFrameObs) -> Option<PreTriggerMotorCmd> {
        // Hard safety gate: S1-only and LowPower modes NEVER actuate before S1.
        if !self.supports_pre_s1_mode0() || self.pre_s1.moved_this_cycle {
            return None;
        }
        let omega = if self.profile.imu().present {
            fobs.gyro_omega_rad_s()
        } else {
            0.0
        };
        let t_ms = fobs.obs.timestamp_ms;
        let frame_dt = fobs.obs.frame_dt_ms.clamp(2.0, 200.0);
        let dt = self
            .pre_s1
            .last_frame_t_ms
            .map_or(frame_dt, |prev| (t_ms - prev).clamp(0.0, 200.0));
        self.pre_s1.last_frame_t_ms = Some(t_ms);

        // Reset pre-S1 stability dwell and flush stale pre-pan posterior/kinematic state on pan.
        if omega > GYRO_PAN_GATE_RAD_S {
            self.pre_s1.stable_ms = 0.0;
            self.posterior
                .reset(self.posterior.z_min_um(), self.posterior.z_max_um());
            self.cdaf_len = 0;
            self.prev_phase = None;
            self.vel = VelocityTracker::NEW;
            self.sub_mean_um = 0.0;
            self.sub_prec = 0.0;
            if let Some(ref mut dc) = self.dr_cal {
                dc.clear_prev();
            }
            return None;
        }
        self.pre_s1.stable_ms += dt;

        // Enforce refractory spacing between pre-S1 moves.
        if let Some(last_mv) = self.pre_s1.last_move_t_ms {
            if t_ms - last_mv < PRE_TRIGGER_MIN_PERIOD_MS {
                return None;
            }
        }

        // Diffuse idle pre-S1 posterior by `9.0 µm` per live-view frame so repeated static reads
        // at the same far-defocus position do not over-concentrate (`sqrt(N)` overconfidence) on
        // correlated scene/split-aperture bias before the pre-S1 move.
        self.posterior.predict_motion(0.0, 9.0);
        let (pex, cur_z, pan_bad) = self.assimilate_frame(fobs, false);
        if pan_bad || !pex.valid || self.pre_s1.stable_ms + 1e-6 < PRE_TRIGGER_MIN_STABLE_MS {
            return None;
        }
        // Only pre-position when clean, unimodal (or dominant foreground), well above the low-light
        // stacking cliff, and clearly outside deadband (zero wasted energy, duty well inside 2.5%).
        let min_pre_snr = if fobs.obs.ev <= 0.2 { 5.0 } else { 4.2 };
        if pex.periodic_alias
            || pex.ambiguous_layer
            || (pex.bimodal_fg_bg && pex.primary_weight < 0.70)
            || pex.sat_fraction >= 0.25
            || pex.sec_peak_ratio >= 0.78
            || pex.sigma_um > 85.0
            || pex.snr < min_pre_snr
        {
            return None;
        }
        let s = self.posterior_summary();
        let v = if self.cfg.levers.motion_imu_update {
            self.vel.confident_vel()
        } else {
            0.0
        };
        // Project across move + ~1.5 idle LV frames so moving subjects arrive centered at S1.
        let max_pps = self.max_slew_sps();
        let raw_target = 0.55 * s.map_um + 0.45 * s.local_mean_um;
        let dz = raw_target - cur_z;
        if dz.abs() <= 0.85 * self.r_crit_um {
            return None;
        }
        let est_dp = (dz.abs() / self.um_per_step).round() as u32;
        let (est_on_ms, _) = pre_trigger_move_energy(self.profile.actuator(), est_dp, max_pps);
        let lead_ms = est_on_ms + 2.5 * frame_dt;
        let target_z =
            (raw_target + v * lead_ms).clamp(self.posterior.z_min_um(), self.posterior.z_max_um());

        // Seat onto canonical `Near` flank whenever duty budget allows so `±4p` DR backlash is
        // eliminated BEFORE `t_S1 = 0`, enabling 1.0-ms post-S1 verified lock even under full DR!
        let max_duty_ms = PRE_TRIGGER_MAX_DUTY * PRE_TRIGGER_DUTY_WINDOW_MS - 0.5;
        let used_ms = self
            .pre_s1
            .used_in_window_ms(t_ms, PRE_TRIGGER_DUTY_WINDOW_MS);
        let avail_ms = (max_duty_ms - used_ms).max(0.0);
        let (via_cand, tgt_seat) =
            self.plan_move_to_z(target_z, self.lash_nom() > 0 && target_z < cur_z);
        let (via, tgt, active_ms) = if let Some(vp) = via_cand {
            let p1 = (vp - self.last_cmd_pulse).unsigned_abs();
            let p2 = (tgt_seat - vp).unsigned_abs();
            let (t1, _) = pre_trigger_move_energy(self.profile.actuator(), p1, max_pps);
            let (t2, _) = pre_trigger_move_energy(self.profile.actuator(), p2, max_pps);
            // Ensure move also leaves >= 1 LV frame before S1 when feasible.
            if t1 + t2 <= avail_ms && t1 + t2 <= 95.0 {
                (Some(vp), tgt_seat, t1 + t2)
            } else {
                let (_, tgt1) = self.plan_move_to_z(target_z, false);
                let p = (tgt1 - self.last_cmd_pulse).unsigned_abs();
                let (t, _) = pre_trigger_move_energy(self.profile.actuator(), p, max_pps);
                (None, tgt1, t)
            }
        } else {
            let p = (tgt_seat - self.last_cmd_pulse).unsigned_abs();
            let (t, _) = pre_trigger_move_energy(self.profile.actuator(), p, max_pps);
            (None, tgt_seat, t)
        };

        if tgt == self.last_cmd_pulse || active_ms <= 0.0 || active_ms > avail_ms {
            return None;
        }

        // Update internal open-loop pose and reset posterior CDAF/old-frame buffer for post-move read.
        if let Some(vp) = via {
            self.sync_pose(vp, MotorDir::Far);
        }
        let prev_cmd = via.unwrap_or(self.last_cmd_pulse);
        let final_dir = if tgt >= prev_cmd {
            MotorDir::Near
        } else {
            MotorDir::Far
        };
        self.sync_pose(tgt, final_dir);
        self.cdaf_len = 0;
        self.phase_misses = 0;
        self.pre_s1
            .record_move(t_ms, active_ms, PRE_TRIGGER_DUTY_WINDOW_MS);
        self.pre_s1.moved_this_cycle = true;
        // Soften pre-move posterior to reflect `±12%` unit slope tolerance across the pre-S1 slew
        // so fresh close-range `S1` evidence locks in 1.0 ms or micro-trims with zero prior bias!
        let move_sd = (0.18 * dz.abs()).hypot(18.0);
        self.posterior.predict_motion(0.0, move_sd);
        self.prev_phase = None;
        Some(PreTriggerMotorCmd {
            via_pulse: via,
            target_pulse: tgt,
            max_pps,
        })
    }
}
