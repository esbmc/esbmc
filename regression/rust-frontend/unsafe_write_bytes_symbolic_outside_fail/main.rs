fn main() {
    let mut a = [7u8; 8];
    let c = esbmc::any_usize();
    esbmc::assume(c <= 8);
    unsafe { a.as_mut_ptr().write_bytes(0, c) };
    let i = esbmc::any_usize();
    esbmc::assume(i < 8);
    assert!(a[i] == 0);
}
