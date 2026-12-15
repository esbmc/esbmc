use std::sync::atomic::{AtomicIsize, Ordering};

fn main() {
    let a = AtomicIsize::new(esbmc::any_isize());
    let old = a.fetch_sub(1, Ordering::Relaxed);
    assert!(a.load(Ordering::Relaxed) < old);
}
