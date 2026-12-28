use std::sync::atomic::{AtomicU8, Ordering};
fn main() {
    let n = esbmc::any_u8();
    {
        static SEEN: AtomicU8 = AtomicU8::new(2);
        SEEN.store(n, Ordering::Relaxed);
    }
    {
        static SEEN: AtomicU8 = AtomicU8::new(3);
        assert!(SEEN.load(Ordering::Relaxed) == 3);
    }
}
