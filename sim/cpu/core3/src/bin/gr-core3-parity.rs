use gr_core3_qemu::parity::run_parity_suite;
use std::process::ExitCode;

fn main() -> ExitCode {
    let report = match run_parity_suite() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("gr-core3-parity failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    for v in &report.payload.conv_vectors {
        if !v.matched_local_scalar {
            eprintln!("PARITY MISMATCH on vector {}", v.name);
            return ExitCode::FAILURE;
        }
    }
    match serde_json::to_string_pretty(&report) {
        Ok(json) => {
            println!("{json}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("failed to serialize parity report: {e}");
            ExitCode::FAILURE
        }
    }
}
