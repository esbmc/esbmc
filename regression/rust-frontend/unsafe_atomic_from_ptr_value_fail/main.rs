use std::sync::atomic::{AtomicU32, Ordering};

fn main() {
    let mut word = 5u32;
    let w = unsafe { AtomicU32::from_ptr(&mut word) };
    w.store(6, Ordering::SeqCst);
    assert!(word == 5);
}
