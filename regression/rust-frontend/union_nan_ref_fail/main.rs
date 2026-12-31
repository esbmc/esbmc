// esbmc-oracle: enclosure draws
union Bits {
    float: f32,
    wide: u32,
}

fn main() {
    let mut b = Bits { wide: 0 };
    let zero = esbmc::any_f32();
    esbmc::assume(zero == 0.0);
    unsafe {
        let r = &mut b.float;
        *r = zero / zero;
        // x86 makes this NaN negative.
        assert!(b.wide == 0x7fc0_0000);
    }
}
