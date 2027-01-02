fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n >= 1 && n <= 64);
    let j = esbmc::any_usize();
    esbmc::assume(j < n);
    let mut v = vec![0u8; n];
    v[j] = 7;
    let mut w = vec![1u8; 2];
    w.extend_from_slice(&v);
    assert!(w.len() == n + 2 && w[1] == 1 && w[j + 2] == 7);
}
