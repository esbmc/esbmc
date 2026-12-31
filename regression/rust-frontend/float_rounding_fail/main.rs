fn main() {
    let x = esbmc::any_f32();
    esbmc::assume(x > 0.0 && x < 1.0e30);
    // Holds over the reals; fails once x is at least 2^24.
    assert!(x + 1.0 != x);
}
