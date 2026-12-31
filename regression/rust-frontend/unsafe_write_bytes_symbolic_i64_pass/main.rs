fn main() {
    let mut a = [-1i64; 4];
    let c = esbmc::any_usize();
    esbmc::assume(c <= 4);
    unsafe { a.as_mut_ptr().write_bytes(0, c) };
    let i = esbmc::any_usize();
    esbmc::assume(i < 4);
    assert!(a[i] == if i < c { 0 } else { -1 });
}
