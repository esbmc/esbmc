use std::sync::atomic::{AtomicU32, Ordering};

static X: [u32; 2] = [5, 6];
static A: AtomicU32 = AtomicU32::new(1);
static mut M: [u32; 2] = [1, 2];

fn main() {
    let p = &raw const X as *mut u32;
    let m = &raw mut M as *mut u32;
    let y = 3u32;
    unsafe {
        // Reads, and writes of no byte, are allowed.
        assert!(p.add(1).read() == 6);
        std::ptr::copy(&raw const y, p, 0);
        std::ptr::copy_nonoverlapping(&raw const y, p, 0);
        std::ptr::write_bytes(p, 0, 0);
        (p as *mut ()).write(());
        std::ptr::copy_nonoverlapping(p, m, 2);
        assert!(m.add(1).read() == 6);
    }
    A.store(2, Ordering::Relaxed);
    assert!(A.load(Ordering::Relaxed) == 2);
}
