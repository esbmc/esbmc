#![feature(widening_mul)]
fn main() {
    let a = esbmc::any_u8();
    let b = esbmc::any_u8();
    let (lo, hi) = a.widening_mul(b);
    assert!((((hi as u16) << 8) | lo as u16) == a as u16 * b as u16);

    let x = esbmc::any_u16();
    let y = esbmc::any_u16();
    let (lo, hi) = x.widening_mul(y);
    assert!((((hi as u32) << 16) | lo as u32) == x as u32 * y as u32);

    assert!(u64::MAX.widening_mul(u64::MAX) == (1, u64::MAX - 1));
    assert!(7u32.widening_mul(0x4000_0000) == (0xC000_0000, 1));
}
