fn main() {
    let n = esbmc::any_i8();
    esbmc::assume(n >= -4 && n <= 3);
    for i in -3..n {
        assert!(i != 2);
    }
}
