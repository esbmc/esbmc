#![feature(allocator_api)]
// A `Weak` keeps the allocation, but no `Rc` is left.
use std::alloc::Global;
use std::rc::Rc;

fn main() {
    let a = Rc::new(esbmc::any_u32());
    let w = Rc::downgrade(&a);
    let p = Rc::as_ptr(&a);
    drop(a);
    unsafe { Rc::increment_strong_count_in(p, Global) };
    assert!(w.weak_count() == 0);
}
