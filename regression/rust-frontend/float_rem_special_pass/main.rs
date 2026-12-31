fn main() {
    let x = esbmc::any_f32();
    esbmc::assume(x.is_finite());
    // A zero divisor and an infinite dividend give NaN.
    let n = x % 0.0;
    assert!(n != n);
    let m = f32::INFINITY % x;
    assert!(m != m);
    // An infinite divisor leaves a finite dividend unchanged.
    assert!(x % f32::INFINITY == x);
    assert!(x % f32::NEG_INFINITY == x);
    // A zero dividend stays zero; a result of zero takes the dividend's sign.
    esbmc::assume(x != 0.0);
    assert!(0.0 % x == 0.0);
    let z = -4.0 % (x * 0.0 + 2.0);
    assert!(z == 0.0 && 1.0 / z < 0.0);
}
