#![feature(nonzero_from_mut)]
use std::num::NonZero;

fn main() {
    let mut x = 1u32;
    let n = NonZero::from_mut(&mut x).unwrap();
    let p = &raw mut *n as *mut u32;
    unsafe { *p = esbmc::any_u32() };
    let _ = n.get();
}
