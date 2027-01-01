#![feature(allocator_api)]
// The `Rc` that the pointer stood for is gone; a `Weak` keeps the allocation.
use std::alloc::Global;
use std::rc::Rc;

fn main() {
    let a = Rc::new(esbmc::any_u32());
    let _w = Rc::downgrade(&a);
    let p = Rc::into_raw(a);
    drop(unsafe { Rc::from_raw_in(p, Global) });
    let a = unsafe { Rc::from_raw_in(p, Global) };
    drop(a);
}
