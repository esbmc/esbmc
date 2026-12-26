use std::sync::atomic::{AtomicU32, Ordering};

static DROPS: AtomicU32 = AtomicU32::new(0);

struct Z;

impl Drop for Z {
    fn drop(&mut self) {
        DROPS.fetch_add(1, Ordering::Relaxed);
    }
}

fn main() {
    let n = esbmc::any_u32();
    let p = std::ptr::NonNull::<Z>::dangling().as_ptr();
    drop(unsafe { Box::from_raw(p) });
    assert!(DROPS.load(Ordering::Relaxed) == n);
}
