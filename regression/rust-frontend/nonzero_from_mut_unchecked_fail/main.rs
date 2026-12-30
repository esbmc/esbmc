#![feature(nonzero_from_mut)]
use std::num::NonZero;

fn main() {
    let mut x = esbmc::any_i32();
    let _ = unsafe { NonZero::from_mut_unchecked(&mut x) };
}
