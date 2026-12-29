fn main() {
    // The all-zero-bits fast path of `vec![x; n]` must not take -0.0.
    let n = vec![-0.0f32; 2];
    assert!(n[1].is_sign_negative());
}
