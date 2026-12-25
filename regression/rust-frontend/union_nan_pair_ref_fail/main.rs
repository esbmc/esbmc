// esbmc-oracle: enclosure draws
union Bits {
    float: f32,
    wide: u32,
}

fn main() {
    let zero = esbmc::any_f32();
    esbmc::assume(zero == 0.0);
    let mut a = Bits { wide: 0 };
    let mut b = Bits { wide: 0 };
    unsafe {
        *(&mut a.float) = f32::NAN;
        (&raw mut b.float).write(zero / zero);
        // x86 makes the second NaN negative.
        assert!(a.wide == b.wide);
    }
}
