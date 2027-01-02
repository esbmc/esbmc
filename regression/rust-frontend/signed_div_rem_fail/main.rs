fn main() {
    let z = esbmc::any_i8();
    esbmc::assume(z == -7);
    assert!(z / 2 == -4);
}
