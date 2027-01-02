#[repr(C)]
union Bits {
    double: f64,
    single: f32,
    wide: u64,
    half: [u32; 2],
}

fn main() {
    let x = esbmc::any_f64();
    esbmc::assume(!x.is_nan());
    let mut b = Bits { double: x };
    unsafe {
        assert!(b.wide == x.to_bits());
        assert!(b.half[1] >> 31 == x.is_sign_negative() as u32);
        b.single = -2.0;
        assert!(b.half[0] == 0xc000_0000);
        assert!(b.half[1] == (x.to_bits() >> 32) as u32);
        b.half = [0, 0x3ff0_0000];
        assert!(b.double == 1.0);
        assert!(b.single == 0.0);
    }
}
