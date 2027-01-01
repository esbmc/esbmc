#![feature(allocator_api)]
use std::alloc::Global;
use std::rc::Rc;

fn main() {
    let x = esbmc::any_u32();
    let a = Rc::new_in(x, Global);
    let b = Rc::clone(&a);
    let (p, alloc) = Rc::into_raw_with_allocator(a);
    let a = unsafe { Rc::from_raw_in(p, alloc) };
    assert!(*a == x && Rc::ptr_eq(&a, &b) && Rc::strong_count(&a) == 2);
}
