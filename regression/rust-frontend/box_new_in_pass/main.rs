#![feature(allocator_api)]
use std::alloc::Global;

fn main() {
    let x = esbmc::any_u32();
    let a = Box::new_in(x, Global);
    let b = Box::try_new(*a).unwrap();
    let c = Box::try_new_in(*b, Global).unwrap();
    let d = Box::pin_in(*c, Global);
    assert!(*a == x && *d == x);
}
