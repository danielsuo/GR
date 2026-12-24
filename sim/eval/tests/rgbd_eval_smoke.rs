use gr_sim_camera::ReadNoiseMode;
use gr_sim_eval::run_fixture_smoke_2d;
use std::path::PathBuf;

#[test]
fn offline_smoke_64x64_closed_loop_2d_optics_is_deterministic_and_safe() {
    let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
    for mode in [ReadNoiseMode::OpticalBlack, ReadNoiseMode::ActiveAreaPostNr] {
        let r1 = run_fixture_smoke_2d(&data_dir, mode).expect("offline fixture smoke 2D");
        assert_eq!(r1.fixture_id, "fixture_smoke_64x64");
        assert_eq!(r1.ev_ladder, vec![12.0, 6.0, 2.0, 0.0, -2.0, -4.0]);
        assert_eq!(r1.bodies.len(), 3);
        for b in &r1.bodies {
            let cap = b.model.spec().lens.max_slew_pps;
            for sc in [&b.stock, &b.candidate] {
                assert_eq!(sc.trials, 6);
                assert_eq!(sc.safety_violations, 0);
                assert_eq!(sc.clamped_cmds, 0);
                assert!(sc.max_applied_pps <= cap);
                assert!(
                    sc.mean_mtf50_ratio.is_finite() && (0.0..=1.0).contains(&sc.mean_mtf50_ratio)
                );
            }
        }
        if mode == ReadNoiseMode::OpticalBlack {
            let r2 = run_fixture_smoke_2d(&data_dir, mode).expect("repeat smoke 2D");
            assert_eq!(
                serde_json::to_vec(&r1).unwrap(),
                serde_json::to_vec(&r2).unwrap(),
                "2D fixture smoke report must be byte-identical across runs"
            );
        }
    }
}
