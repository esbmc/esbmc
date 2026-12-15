fn main() {
    let a = esbmc::any_i16();
    esbmc::assume(a > -100 && a < 100);
    assert_ne!(a * 2, 6);
}
