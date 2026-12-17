fn main() {
    let x = esbmc::any_i8();
    esbmc::assume(x < 0);
    assert!(x >> 1 > 0);
}
