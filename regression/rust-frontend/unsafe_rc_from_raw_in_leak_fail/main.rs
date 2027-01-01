#![feature(allocator_api)]
use std::alloc::Global;
use std::rc::Rc;

fn main() {
    let (p, alloc) = Rc::into_raw_with_allocator(Rc::new_in(esbmc::any_u8(), Global));
    let a = unsafe { Rc::from_raw_in(p, alloc) };
    std::mem::forget(a);
}
