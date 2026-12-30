use std::sync::atomic::{AtomicU8, Ordering::SeqCst};
use std::sync::LazyLock;

static RUNS: AtomicU8 = AtomicU8::new(0);
static SETUP: LazyLock<()> = LazyLock::new(|| {
    RUNS.fetch_add(1, SeqCst);
});

fn main() {
    *SETUP;
    *SETUP;
    assert!(RUNS.load(SeqCst) == 1);
}
