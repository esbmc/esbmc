use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

static N: AtomicU32 = AtomicU32::new(0);

extern "C" fn early() {
    N.store(1, Relaxed);
}
#[used]
#[cfg_attr(target_os = "macos", unsafe(link_section = "__DATA,__mod_init_func"))]
#[cfg_attr(not(target_os = "macos"), unsafe(link_section = ".init_array"))]
static EARLY: extern "C" fn() = early;

// Fails natively: the C runtime calls `early` before `main`.
fn main() {
    assert!(N.load(Relaxed) == 0);
}
