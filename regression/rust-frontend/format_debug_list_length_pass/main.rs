fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n <= 1);
    let s = format!("{:?}", &[()][..n]);
    assert!(s.len() == 2 + 2 * n);
}
