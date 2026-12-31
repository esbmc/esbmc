#![feature(widening_mul)]
fn main() {
    let a = esbmc::any_u8();
    let b = esbmc::any_u8();
    let (_, hi) = a.widening_mul(b);
    assert!(hi == 0);
}
