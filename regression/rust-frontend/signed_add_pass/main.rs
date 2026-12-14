fn main() {
    let x = esbmc::any_i8();
    esbmc::assume(x < 0);
    let y = x + 1;
    let z = y - 1;
    assert!(z == x);
    assert!(y <= 0);
}
