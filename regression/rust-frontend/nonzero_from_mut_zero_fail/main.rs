#![feature(nonzero_from_mut)]
use std::num::NonZero;

fn main() {
    let mut x = esbmc::any_u8();
    assert!(NonZero::from_mut(&mut x).is_some());
}
