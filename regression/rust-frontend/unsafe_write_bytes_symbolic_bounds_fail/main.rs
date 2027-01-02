fn main() {
    let mut a = [0u32; 8];
    let c = esbmc::any_usize();
    esbmc::assume(c <= 9);
    unsafe { a.as_mut_ptr().write_bytes(0, c) };
    assert!(a[0] == 0);
}
