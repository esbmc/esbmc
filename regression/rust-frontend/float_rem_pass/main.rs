fn main() {
    let a = esbmc::any_i8();
    let b = esbmc::any_i8();
    esbmc::assume(-7 <= a && a <= 7);
    esbmc::assume(-3 <= b && b <= 3 && b != 0);
    let x = a as f32;
    let y = b as f32;
    let r = x % y;
    // fmod agrees with integer remainder.
    assert!(r == ((a % b) as f32));
    assert!(r.abs() < y.abs());
}
