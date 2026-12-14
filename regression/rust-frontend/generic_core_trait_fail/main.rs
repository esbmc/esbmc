use std::ops::{Add, Mul};

// `+` and `*` on a generic T call core's `Add::add` and `Mul::mul` for u8,
// which keep the overflow checks of the calling crate.
fn affine<T: Add<Output = T> + Mul<Output = T> + Copy>(a: T, x: T, b: T) -> T {
    a * x + b
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 60);
    assert!(affine(2u8, x, 1) % 2 == 1);
    assert!(affine(5u8, x, 10) >= 10);
}
