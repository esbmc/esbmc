use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

#[cfg_attr(target_os = "macos", unsafe(link_section = "__DATA,calls"))]
#[cfg_attr(not(target_os = "macos"), unsafe(link_section = "calls"))]
static CALLS: AtomicU8 = AtomicU8::new(0);
#[cfg_attr(target_os = "macos", unsafe(link_section = "__DATA,limit"))]
#[cfg_attr(not(target_os = "macos"), unsafe(link_section = ".data.limit"))]
static LIMIT: u8 = 9;

#[unsafe(no_mangle)]
#[cfg_attr(target_os = "macos", unsafe(link_section = "__TEXT,hot"))]
#[cfg_attr(not(target_os = "macos"), unsafe(link_section = ".text.hot"))]
extern "C" fn esbmc_bounded(x: u8) -> u8 {
    CALLS.fetch_add(1, Relaxed);
    x.min(LIMIT)
}

fn main() {
    let y = esbmc_bounded(esbmc::any_u8());
    assert!(CALLS.load(Relaxed) == 1);
    assert!(y <= 9);
}
