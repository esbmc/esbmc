#![feature(widening_mul)]
fn main() {
    let a = esbmc::any_u8();
    let b = esbmc::any_u8();
    let c = esbmc::any_u8();
    let (lo, _) = a.carrying_mul(b, c);
    assert!(lo == a.wrapping_mul(b));
}
