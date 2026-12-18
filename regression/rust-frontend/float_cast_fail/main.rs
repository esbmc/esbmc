fn main() {
    let x = esbmc::any_f64();
    esbmc::assume(x >= 0.5 && x < 1.0);
    // `as` truncates toward zero, so this is 0, not 1.
    let i = x as u8;
    assert!(i == 1);
}
