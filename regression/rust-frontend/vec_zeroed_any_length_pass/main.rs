fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n >= 1 && n <= isize::MAX as usize / 4);
    let v = vec![0u32; n];
    let i = esbmc::any_usize();
    esbmc::assume(i < n);
    assert!(v.len() == n && v[i] == 0);
}
