#![feature(allocator_api)]
use std::alloc::Global;
use std::rc::Rc;

fn main() {
    let a: Rc<u32> = unsafe { Rc::from_raw_in(std::ptr::null(), Global) };
    std::mem::forget(a);
}
