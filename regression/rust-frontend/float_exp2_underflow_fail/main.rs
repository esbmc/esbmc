// esbmc-oracle: enclosure draws
fn main() {
    let x = esbmc::any_f64();
    // Half the smallest subnormal and less rounds to zero.
    esbmc::assume(x < -1080.0 && x > -1.0e6);
    assert!(x.exp2() > 0.0);
}
