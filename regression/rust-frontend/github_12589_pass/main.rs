fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n < 8);
    let mut sum = 0;
    for o in [0, n] {
        sum += o;
    }
    assert!(sum == n);
}
