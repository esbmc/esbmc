#![feature(allocator_api)]
use std::alloc::Global;
use std::rc::Rc;

fn main() {
    let (p, alloc) = Rc::into_raw_with_allocator(Rc::new(esbmc::any_u8()));
    drop(unsafe { Rc::from_raw_in(p, alloc) });
    let a = unsafe { Rc::from_raw_in(p, Global) };
    std::mem::forget(a);
}
