// The second NaN reaches the read through a merge of two paths.
// esbmc-oracle: enclosure draws
fn main() {
    let zero = esbmc::any_f32();
    esbmc::assume(zero == 0.0);
    let nan = f32::NAN;
    let mut x = 1.0;
    let divide = esbmc::any_bool();
    if divide {
        // x86 makes this NaN negative.
        x = zero / zero;
    }
    let (p, q) = ((&raw const nan).cast::<u32>(), (&raw const x).cast::<u32>());
    assert!(!divide || unsafe { *p == *q });
}
