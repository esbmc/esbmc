use std::sync::atomic::{AtomicU8, Ordering};

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x != 7);
    let a = AtomicU8::new(x);
    let _ = a.compare_exchange(5, 7, Ordering::SeqCst, Ordering::SeqCst);
    assert!(a.load(Ordering::SeqCst) != 7);
}
