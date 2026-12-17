fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n <= 6);
    // Only the iteration that reaches n - 1 = 5 fails.
    for i in 1..n {
        assert!(i != 5);
    }
}
