// esbmc-oracle: enclosure draws
union Bits {
    float: f32,
    wide: u32,
}

fn main() {
    let zero = esbmc::any_f32();
    esbmc::assume(zero == 0.0);
    let a = Bits { float: f32::NAN };
    let b = Bits { float: zero / zero };
    // x86 makes the second NaN negative.
    unsafe {
        assert!(a.wide == b.wide);
    }
}
