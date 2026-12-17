#![feature(nonzero_bitwise)]
use std::num::NonZero;

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x != 0);
    let a = NonZero::new(x).unwrap();
    assert!(a.rotate_left(1).get() == x << 1);
}
