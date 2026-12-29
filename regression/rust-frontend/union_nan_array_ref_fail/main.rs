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
        *std::array::from_mut(&mut a.float) = [f32::NAN];
        *(&raw mut b.float).cast::<[f32; 1]>() = [zero / zero];
        assert!(a.float.is_nan() && b.float.is_nan());
        // x86 makes the second NaN negative.
        assert!(a.wide == b.wide);
    }
}
