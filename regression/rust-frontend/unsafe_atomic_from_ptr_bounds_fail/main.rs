use std::sync::atomic::{AtomicU32, Ordering};

fn main() {
    let mut byte = esbmc::any_u8();
    let p = (&raw mut byte) as *mut u32;
    let a = unsafe { AtomicU32::from_ptr(p) };
    let v = a.load(Ordering::SeqCst);
    assert!(v == v);
}
