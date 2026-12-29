#![feature(widening_mul)]
fn main() {
    let a = esbmc::any_u8();
    let b = esbmc::any_u8();
    let c = esbmc::any_u8();
    let (lo, hi) = a.carrying_mul(b, c);
    assert!((((hi as u16) << 8) | lo as u16) == a as u16 * b as u16 + c as u16);

    let (lo, hi) = a.carrying_mul_add(b, c, c);
    assert!((((hi as u16) << 8) | lo as u16) == a as u16 * b as u16 + 2 * c as u16);

    assert!(u64::MAX.carrying_mul(u64::MAX, u64::MAX) == (0, u64::MAX));
}
