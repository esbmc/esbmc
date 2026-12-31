fn main() {
    // 2^128 - 1 rounds to 2^128, which overflows f32 to infinity.
    assert!(u128::MAX as f32 != f32::INFINITY);
}
