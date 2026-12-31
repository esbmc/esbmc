// esbmc-oracle: enclosure draws
fn main() {
    let x = esbmc::any_f32();
    esbmc::assume(x < 1.0);
    // Zero gives an infinity and a negative number NaN.
    esbmc::assume(!(x > 0.0));
    assert!(x == 0.0 || !x.ln().is_nan());
}
