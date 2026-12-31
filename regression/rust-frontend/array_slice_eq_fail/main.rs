fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n <= 3);
    let v = [9u32, 8, 7];
    let a = [9u32, 8];
    assert!(a != v[..n]);
}
