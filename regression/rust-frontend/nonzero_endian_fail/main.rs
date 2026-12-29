#![feature(nonzero_bitwise)]
use std::num::NonZero;

fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x != 0);
    let a = NonZero::new(x).unwrap();
    assert!(a.to_le().get() == x.swap_bytes());
}
