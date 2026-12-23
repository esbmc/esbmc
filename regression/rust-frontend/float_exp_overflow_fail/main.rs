// esbmc-oracle: enclosure draws
fn main() {
    let x = esbmc::any_f32();
    // e^x exceeds f32::MAX from about 88.8.
    esbmc::assume(x > 100.0 && x < 1000.0);
    assert!(x.exp().is_finite());
}
