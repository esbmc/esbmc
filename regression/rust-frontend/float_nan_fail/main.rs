fn main() {
    let x = esbmc::any_f32();
    let y = x;
    // Fails only for NaN, which is unequal to itself.
    assert!(x == y);
}
