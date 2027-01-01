#![feature(allocator_api)]
use std::alloc::Global;

// The length of `a` is symbolic.
fn main() {
    let n = esbmc::any_usize();
    let i = esbmc::any_usize();
    esbmc::assume(n <= 1000 && i < n);
    let a = unsafe { Box::<[u32]>::new_zeroed_slice_in(n, Global).assume_init() };
    let b = unsafe { Box::<[u32]>::try_new_zeroed_slice(2).unwrap().assume_init() };
    let c = unsafe { Box::<[u32]>::try_new_zeroed_slice_in(2, Global).unwrap().assume_init() };
    assert!(a[i] == 0 && b[1] == 0 && c[1] == 0);
}
