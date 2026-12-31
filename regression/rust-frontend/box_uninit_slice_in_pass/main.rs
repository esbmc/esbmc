#![feature(allocator_api)]
use std::alloc::Global;

// The length of `a` is symbolic.
fn main() {
    let n = esbmc::any_usize();
    let i = esbmc::any_usize();
    esbmc::assume(n <= 1000 && i < n);
    let x = esbmc::any_u32();
    let mut a = Box::<[u32]>::new_uninit_slice_in(n, Global);
    let mut b = Box::<[u32]>::try_new_uninit_slice(2).unwrap();
    let mut c = Box::<[u32]>::try_new_uninit_slice_in(2, Global).unwrap();
    a[i].write(x);
    b[1].write(x);
    c[1].write(x);
    let (a, b, c) = unsafe { (a[i].assume_init(), b[1].assume_init(), c[1].assume_init()) };
    assert!(a == x && b == x && c == x);
}
