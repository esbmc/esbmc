#[derive(Clone, Copy)]
union Bits {
    float: f32,
    wide: u32,
    bytes: [u8; 4],
}

struct Tagged {
    tag: u8,
    bits: [Bits; 2],
}

fn sign(b: Bits) -> bool {
    unsafe { b.bytes[3] >> 7 == 1 }
}

fn main() {
    let x = esbmc::any_f32();
    esbmc::assume(!x.is_nan());
    let mut t = Tagged { tag: 1, bits: [Bits { float: x }, Bits { wide: 0 }] };
    t.tag = 2;
    t.bits[1].float = -2.0;
    unsafe {
        assert!(t.bits[0].wide == x.to_bits());
        assert!(t.bits[1].wide == 0xc000_0000);
        t.bits[1].bytes[3] = 0x40;
        assert!(t.bits[1].float == 2.0);
        assert!(t.bits[0].float == x);
    }
    assert!(sign(t.bits[0]) == x.is_sign_negative());
    assert!(t.tag == 2);
}
