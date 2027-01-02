fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n >= 1 && n <= 1 << 20);
    let i = esbmc::any_usize();
    esbmc::assume(i < n);
    let mut v = vec![0u8; n];
    v[i] = 7;
    let b = unsafe { Box::from_raw(Box::into_raw(v.into_boxed_slice())) };
    assert!(b.len() == n && b[i] == 7);
}
