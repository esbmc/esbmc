fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x > 0);
    let y = x - 1;
    assert!(y < x);
}
