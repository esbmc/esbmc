// esbmc-oracle: enclosure draws
fn main() {
    let zero = esbmc::any_f64();
    esbmc::assume(zero == 0.0);
    // x86 makes the second NaN negative.
    let x = Box::new(f64::NAN);
    let y = Box::new(zero / zero);
    let (p, q) = ((&raw const *x).cast::<u64>(), (&raw const *y).cast::<u64>());
    assert!(unsafe { *p == *q });
}
