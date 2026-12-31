use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

static N: AtomicU32 = AtomicU32::new(0);

struct Sink;
impl Sink {
    #[unsafe(export_name = "write")]
    extern "C" fn put(_: i32, _: *const u8, n: usize) -> isize {
        N.store(1, Relaxed);
        n as isize
    }
}

// Fails natively: std prints through this `write`.
fn main() {
    println!("text");
    assert!(N.load(Relaxed) == 0);
}
