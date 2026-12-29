// esbmc-oracle: enclosure draws
union Bits {
    float: f32,
    wide: u32,
}

fn main() {
    let zero = esbmc::any_f32();
    esbmc::assume(zero == 0.0);
    // x86 makes the second NaN negative.
    let nans = [f32::NAN, zero / zero];
    let mut b = [Bits { wide: 0 }, Bits { wide: 0 }];
    let mut i = 0;
    while i < 2 {
        b[i].float = nans[i];
        i += 1;
    }
    unsafe {
        assert!(b[0].wide == b[1].wide);
    }
}
