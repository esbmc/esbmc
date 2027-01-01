#![feature(allocator_api)]
use std::alloc::Global;
use std::rc::Rc;

fn main() {
    let x = esbmc::any_u32();
    let a = unsafe { Rc::from_raw_in(&x, Global) };
    std::mem::forget(a);
}
