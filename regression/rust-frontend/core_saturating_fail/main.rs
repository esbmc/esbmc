// Saturation, not wrapping: the sum of two large values is i8::MAX.
fn main() {
    let x = esbmc::any_i8();
    let y = esbmc::any_i8();
    esbmc::assume(x > 100 && y > 100);
    assert!(x.saturating_add(y) != i8::MAX);
}
