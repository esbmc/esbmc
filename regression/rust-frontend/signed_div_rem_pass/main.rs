fn main() {
    let a = esbmc::any_i8();
    let b = esbmc::any_i8();
    esbmc::assume(b != 0);
    esbmc::assume(a != i8::MIN || b != -1);
    let q = a / b;
    let r = a % b;
    // Rust truncates towards zero: the remainder takes the dividend's sign.
    assert!(q as i16 * b as i16 + r as i16 == a as i16);
    assert!(a >= 0 || r <= 0);
    assert!(a <= 0 || r >= 0);
    assert!(-7i8 / 2 == -3 && -7i8 % 2 == -1);
}
