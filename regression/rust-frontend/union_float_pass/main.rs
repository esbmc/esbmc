#[derive(Clone, Copy)]
union Bits {
    float: f32,
    wide: u32,
}

fn main() {
    let x = esbmc::any_f32();
    esbmc::assume(!x.is_nan());
    let mut b = Bits { float: x };
    unsafe {
        assert!(b.wide == x.to_bits());
        b.wide ^= 1 << 31;
        assert!(b.float == -x);
        assert!(b.wide != x.to_bits());
        b.float = 1.5;
        assert!(b.wide == 0x3fc0_0000);
    }
    let w = esbmc::any_u32();
    let c = Bits { wide: w };
    let copy = c;
    unsafe {
        assert!(copy.wide == w);
        assert!(c.float.is_nan() == (w & 0x7fff_ffff > 0x7f80_0000));
        assert!(c.float.is_nan() || c.float.to_bits() == w);
    }
}
