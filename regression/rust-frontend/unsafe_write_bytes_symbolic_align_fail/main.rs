fn main() {
    let mut a = [0u8; 16];
    let c = esbmc::any_usize();
    esbmc::assume(c >= 1 && c <= 2);
    let p = unsafe { &raw mut a[1] } as *mut u32;
    unsafe { p.write_bytes(0, c) };
    assert!(a[1] == 0);
}
