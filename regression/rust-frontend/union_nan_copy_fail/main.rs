// esbmc-oracle: enclosure draws
union Bits {
    double: f64,
    wide: u64,
}

fn main() {
    let zero = esbmc::any_f64();
    esbmc::assume(zero == 0.0);
    let mut a = Bits { wide: 0 };
    let mut b = Bits { wide: 0 };
    // x86 makes the second NaN negative.
    let nans = [f64::NAN, zero / zero];
    unsafe {
        std::ptr::copy_nonoverlapping(&nans[0], &mut a.double, 1);
        std::ptr::copy_nonoverlapping(&nans[1], &mut b.double, 1);
        assert!(a.double.is_nan() && b.double.is_nan());
        assert!(a.wide == b.wide);
    }
}
