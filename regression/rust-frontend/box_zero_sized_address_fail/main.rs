use std::sync::atomic::{AtomicU32, Ordering};

static DROPS: AtomicU32 = AtomicU32::new(0);

struct Z;

impl Drop for Z {
    fn drop(&mut self) {
        DROPS.fetch_add(1, Ordering::Relaxed);
    }
}

fn main() {
    let owner = Box::into_raw(Box::new(7u32));
    // Dropping this box does not free the `u32`, which is leaked.
    drop(unsafe { Box::from_raw(owner as *mut Z) });
}
