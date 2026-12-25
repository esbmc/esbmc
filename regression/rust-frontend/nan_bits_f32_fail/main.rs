// esbmc-oracle: enclosure draws
fn bits(x: &f32) -> u32 {
    unsafe { *(x as *const f32).cast::<u32>() }
}

fn main() {
    let zero = esbmc::any_f32();
    esbmc::assume(zero == 0.0);
    let nan = f32::NAN;
    // x86 makes this NaN negative.
    let other = zero / zero;
    assert!(nan.is_nan() && other.is_nan());
    assert!(bits(&nan) == bits(&other));
}
