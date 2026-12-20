use std::sync::atomic::{AtomicU8, Ordering};

fn main() {
    let p: *mut u8;
    {
        let mut x = esbmc::any_u8();
        p = &raw mut x;
    }
    let a = unsafe { AtomicU8::from_ptr(p) };
    let v = a.load(Ordering::SeqCst);
    assert!(v == v);
}
