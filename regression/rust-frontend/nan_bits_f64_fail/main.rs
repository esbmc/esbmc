// esbmc-oracle: enclosure draws
fn main() {
    let zero = esbmc::any_f64();
    esbmc::assume(zero == 0.0);
    // x86 makes the second NaN negative.
    let nans = [f64::NAN, zero / zero];
    let words = nans.as_ptr().cast::<u64>();
    assert!(unsafe { *words == *words.add(1) });
}
