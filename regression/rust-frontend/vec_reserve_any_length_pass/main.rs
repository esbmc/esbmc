fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n >= 1 && n <= 1 << 16);
    let j = esbmc::any_usize();
    esbmc::assume(j < n);
    let mut v = vec![0u8; n];
    v[j] = 7;
    v.reserve(1);
    assert!(v.capacity() > n && v[j] == 7);
}
