// esbmc-oracle: enclosure draws
union Bits {
    double: f64,
    wide: u64,
}

fn main() {
    let zero = esbmc::any_f64();
    esbmc::assume(zero == 0.0);
    let mut a = Bits { double: 2.0 };
    let mut b = Bits { double: 1.0 };
    let mut positive = f64::NAN;
    // x86 makes this NaN negative.
    let mut negative = zero / zero;
    unsafe {
        std::mem::swap(&mut positive, &mut a.double);
        std::mem::swap(&mut b.double, &mut negative);
        assert!(positive == 2.0 && negative == 1.0);
        assert!(a.wide == b.wide);
    }
}
