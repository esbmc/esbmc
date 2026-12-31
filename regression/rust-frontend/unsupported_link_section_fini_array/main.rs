use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

static N: AtomicU32 = AtomicU32::new(0);

extern "C" fn late() {
    assert!(N.load(Relaxed) == 0);
}

// Fails natively: the C runtime calls `late` after `main`.
fn main() {
    #[used]
    #[cfg_attr(target_os = "macos", unsafe(link_section = "__DATA,__mod_term_func"))]
    #[cfg_attr(not(target_os = "macos"), unsafe(link_section = ".fini_array.1"))]
    static LATE: extern "C" fn() = late;

    N.store(1, Relaxed);
}
