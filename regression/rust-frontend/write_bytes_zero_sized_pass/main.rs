// No byte is written, whatever the count.
fn main() {
    let mut x = [esbmc::any_u32(); 2];
    let y = x;
    let n = esbmc::any_usize();
    let p = &raw mut x as *mut u32;
    unsafe {
        std::ptr::write_bytes(p as *mut (), 1, n);
        std::ptr::write_bytes(p as *mut [u32; 0], 1, 3);
    }
    assert!(x == y);
}
