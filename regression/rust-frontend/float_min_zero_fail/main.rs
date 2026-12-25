fn main() {
    // esbmc-oracle: enclosure draws
    // Rust leaves open which zero is returned. Unoptimised x86 code returns the
    // second operand, Kani's model the first.
    let m = (-0.0f32).min(0.0);
    assert!(m.is_sign_negative());
}
