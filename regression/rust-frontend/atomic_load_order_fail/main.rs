use std::sync::atomic::{AtomicU16, Ordering};

fn order(release: bool) -> Ordering {
    if release {
        Ordering::Release
    } else {
        Ordering::Acquire
    }
}

fn main() {
    let a = AtomicU16::new(1);
    assert!(a.load(order(esbmc::any_bool())) == 1);
}
