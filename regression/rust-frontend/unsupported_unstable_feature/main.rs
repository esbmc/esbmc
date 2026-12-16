#![feature(nonzero_from_mut)]
use std::num::NonZero;

fn main() {
    let mut x = esbmc::any_u8();
    let _ = NonZero::<u8>::from_mut(&mut x);
}
