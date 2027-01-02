fn main() {
    let a = 1.0f32 + f32::EPSILON;
    let b = -(1.0f32 + 2.0 * f32::EPSILON);
    // a * a rounds to -b, so only an unfused multiply-add gives 0.
    assert!(a.mul_add(a, b) == a * a + b);
}
