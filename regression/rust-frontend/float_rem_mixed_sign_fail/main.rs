fn main() {
    let x = esbmc::any_f32();
    let y = esbmc::any_f32();
    esbmc::assume(x == 5.0 && y == -3.0);
    // 5.0 % -3.0 is 2.0, the sign of the dividend.
    assert!(x % y < 0.0);
}
