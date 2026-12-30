#![feature(nonzero_from_mut)]
use std::num::NonZero;

fn main() {
    let old = esbmc::any_u32();
    let mut x = old;
    if let Some(n) = NonZero::from_mut(&mut x) {
        *n = NonZero::new(7).unwrap();
    }
    assert!(x == old);
}
