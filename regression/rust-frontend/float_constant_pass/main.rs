fn main() {
    assert!(4.0f32.sqrt() == 2.0 && 1.0 / (-0.0f32).sqrt() == f32::NEG_INFINITY);
    assert!(2.5f32.round() == 3.0 && 2.5f32.round_ties_even() == 2.0);
    assert!((-2.5f32).round() == -3.0 && (-2.5f32).trunc() == -2.0);
    assert!(1.0 / (-0.4f32).round() == f32::NEG_INFINITY);
    assert!(3.0f32.copysign(-0.0) == -3.0 && (-3.0f32).copysign(1.0) == 3.0);
    let a = 1.0f32 + f32::EPSILON;
    let b = -(1.0f32 + 2.0 * f32::EPSILON);
    assert!(a * a + b == 0.0 && a.mul_add(a, b) == f32::EPSILON * f32::EPSILON);
    assert!(2.0f64.sqrt() * 2.0f64.sqrt() != 2.0);
    let e = 1.0f64 + f64::EPSILON;
    let f = -(1.0f64 + 2.0 * f64::EPSILON);
    assert!(e * e + f == 0.0 && e.mul_add(e, f) == f64::EPSILON * f64::EPSILON);
    assert!((-7.5f64).floor() == -8.0 && 7.5f64.ceil() == 8.0 && (-0.5f64).abs() == 0.5);
}
