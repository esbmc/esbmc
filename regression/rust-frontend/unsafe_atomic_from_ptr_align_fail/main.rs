use std::sync::atomic::{AtomicU32, Ordering};

fn main() {
    let mut bytes = [esbmc::any_u8(); 8];
    let p = (&raw mut bytes[1]) as *mut u32;
    let a = unsafe { AtomicU32::from_ptr(p) };
    let v = a.load(Ordering::SeqCst);
    assert!(v == v);
}
