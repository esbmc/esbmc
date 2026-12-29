fn main() {
    let mut a = [0u32; 8];
    let c = esbmc::any_usize();
    esbmc::assume(c >= 1 && c <= 8);
    unsafe { a.as_mut_ptr().write_bytes(1, c) };
    assert!(a[0] == 1);
}
