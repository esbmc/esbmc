#![feature(nonzero_from_mut)]
use std::num::NonZero;

fn main() {
    let old = esbmc::any_u64();
    esbmc::assume(old != 0);
    let mut x = old;
    let n = unsafe { NonZero::from_mut_unchecked(&mut x) };
    assert!(n.get() == old);
    *n = n.saturating_add(1);
    assert!(x == old.saturating_add(1));
}
