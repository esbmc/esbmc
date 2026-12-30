fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n >= 1 && n <= isize::MAX as usize / 4);
    let mut v = vec![0u32; n];
    let i = esbmc::any_usize();
    esbmc::assume(i < n);
    v[n - 1] = 1;
    assert!(v.len() == n && v[i] == 0);
}
