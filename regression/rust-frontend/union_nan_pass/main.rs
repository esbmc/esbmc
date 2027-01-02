#[repr(C)]
union Bits {
    float: f32,
    wide: u32,
    double: f64,
    long: u64,
}

fn main() {
    let nan = esbmc::any_f32();
    esbmc::assume(nan.is_nan());
    let mut b = Bits { long: 0 };
    b.float = nan;
    unsafe {
        assert!(b.wide & 0x7fff_ffff > 0x7f80_0000);
        assert!(b.float.is_nan());
        assert!(b.long >> 32 == 0);
        let copy = b.wide;
        assert!(copy == b.wide);
        b.double = f64::NAN;
        assert!(b.long & (u64::MAX >> 1) > 0x7ff0_0000_0000_0000);
        b.float = 1.0;
        assert!(b.wide == 0x3f80_0000);
    }
}
