use std::process::{ExitCode, Termination};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

static N: AtomicU32 = AtomicU32::new(0);

struct Status;
impl Termination for Status {
    fn report(self) -> ExitCode {
        assert!(N.load(Relaxed) == 0);
        ExitCode::SUCCESS
    }
}

// Fails natively: std calls `report` after `main`.
fn main() -> Status {
    N.store(1, Relaxed);
    Status
}
