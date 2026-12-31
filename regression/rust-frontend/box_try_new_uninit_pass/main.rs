#![feature(allocator_api)]
use std::alloc::Global;

fn main() {
    let x = esbmc::any_u32();
    let mut a = Box::<u32>::try_new_uninit().unwrap();
    let mut b = Box::<u32>::try_new_uninit_in(Global).unwrap();
    let mut c = Box::<u32>::new_uninit_in(Global);
    a.write(x);
    b.write(x);
    c.write(x);
    let (a, b, c) = unsafe { (a.assume_init(), b.assume_init(), c.assume_init()) };
    assert!(*a == x && *b == x && *c == x);
}
