fn main() {
    let x = esbmc::any_f32();
    // min may return either zero for min(-0.0, 0.0).
    assert!(x.min(1.0) <= 1.0);
}
