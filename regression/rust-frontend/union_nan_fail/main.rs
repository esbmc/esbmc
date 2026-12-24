// esbmc-oracle: enclosure draws
union Bits {
    float: f32,
    wide: u32,
}

fn main() {
    let zero = esbmc::any_f32();
    esbmc::assume(zero == 0.0);
    let b = Bits { float: zero / zero };
    // x86 makes this NaN negative.
    assert!(unsafe { b.wide } == 0x7fc0_0000);
}
