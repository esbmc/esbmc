#![feature(allocator_api)]
use std::alloc::Global;
use std::rc::Rc;

fn main() {
    let x = esbmc::any_u32();
    let a = Rc::try_new_in(x, Global).unwrap();
    assert!(*a != x);
}
