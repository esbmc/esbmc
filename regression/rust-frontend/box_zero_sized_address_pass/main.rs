use std::sync::atomic::{AtomicU32, Ordering};

static DROPS: AtomicU32 = AtomicU32::new(0);

struct Z;

impl Drop for Z {
    fn drop(&mut self) {
        DROPS.fetch_add(1, Ordering::Relaxed);
    }
}

fn main() {
    let mut z = std::mem::ManuallyDrop::new(Z);
    drop(unsafe { Box::from_raw(&raw mut *z) });
    let owner = Box::into_raw(Box::new(7u32));
    drop(unsafe { Box::from_raw(owner as *mut Z) });
    let owner = unsafe { Box::from_raw(owner) };
    assert!(*owner == 7);
    assert!(DROPS.load(Ordering::Relaxed) == 2);
}
