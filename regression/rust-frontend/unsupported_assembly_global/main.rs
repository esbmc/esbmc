use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

static N: AtomicU32 = AtomicU32::new(0);

#[unsafe(no_mangle)]
extern "C" fn early() {
    N.store(1, Relaxed);
}
#[cfg(not(target_os = "macos"))]
std::arch::global_asm!(
    ".pushsection .init_array,\"aw\"",
    ".quad early",
    ".popsection"
);
#[cfg(target_os = "macos")]
std::arch::global_asm!(".mod_init_func", ".p2align 3", ".quad _early", ".text");

// Fails natively: the C runtime calls `early` before `main`.
fn main() {
    assert!(N.load(Relaxed) == 0);
}
