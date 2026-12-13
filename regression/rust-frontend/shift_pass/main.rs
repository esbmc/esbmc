fn main() {
    let val = esbmc::any_i32();
    let dist = esbmc::any_u8();
    esbmc::assume(dist < 32);
    // >> on a signed value rounds towards negative infinity.
    let r = (val >> dist) as i64;
    let p = 1i64 << dist;
    assert!(r * p <= val as i64 && (val as i64) < r * p + p);
    // << drops the bits shifted out without an overflow panic.
    assert!(0x40i8 << 1 == i8::MIN);
    assert!((esbmc::any_u8() | 1) << 7 == 128);
    assert!(0xF0u8 >> 4 == 0x0F);
}
