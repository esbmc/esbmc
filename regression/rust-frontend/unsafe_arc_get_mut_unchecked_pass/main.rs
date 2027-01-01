#![feature(get_mut_unchecked)]
use std::sync::Arc;

fn main() {
    let (x, y) = (esbmc::any_u32(), esbmc::any_u32());
    let mut a = Arc::new(x);
    let b = a.clone();
    *unsafe { Arc::get_mut_unchecked(&mut a) } = y;
    assert!(*a == y && *b == y && Arc::strong_count(&a) == 2);
}
