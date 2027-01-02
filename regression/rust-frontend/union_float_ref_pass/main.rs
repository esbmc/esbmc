union Bits {
    float: f32,
    wide: u32,
}

fn negate(x: &mut f32) {
    *x = -*x;
}

fn main() {
    let x = esbmc::any_f32();
    esbmc::assume(!x.is_nan());
    let mut b = Bits { float: x };
    unsafe {
        negate(&mut b.float);
        assert!(b.wide == x.to_bits() ^ 0x8000_0000);
        let p = &raw mut b.wide;
        *p = 0x4040_0000;
        assert!(b.float == 3.0);
        *p.cast::<f32>() = 1.0;
        assert!(b.wide == 0x3f80_0000);
    }
}
