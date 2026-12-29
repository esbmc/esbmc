fn main() {
    let x = 0.0f32;
    // cos(0) is exactly 1.
    assert!(x.cos() < 1.0);
}
