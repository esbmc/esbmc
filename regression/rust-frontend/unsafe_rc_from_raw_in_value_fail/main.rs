#![feature(allocator_api)]
use std::rc::Rc;

fn main() {
    let x = esbmc::any_u32();
    let (p, alloc) = Rc::into_raw_with_allocator(Rc::new(x));
    let a = unsafe { Rc::from_raw_in(p, alloc) };
    assert!(*a != x);
}
