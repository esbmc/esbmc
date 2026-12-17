fn main() {
    let x = esbmc::any_i8();
    esbmc::assume(x < 0);
    assert!(x >> 1 < 0);
    assert!(x << 0 == x);
    let u = esbmc::any_u8();
    esbmc::assume(u >= 128);
    assert!(u >> 1 < 128);
    let s = esbmc::any_u32();
    esbmc::assume(s < 8);
    assert!(1u8 << s != 0);
    assert!(-8i64 >> 2u8 == -2);
    assert!(x & !x == 0);
    assert!(x | !x == -1);
    assert!(x ^ x == 0);
    assert!(u & 0x80 == 0x80);
    let b = esbmc::any_bool();
    assert!(b ^ !b);
    assert!(!(b & !b));
    assert!(b | !b);
}
