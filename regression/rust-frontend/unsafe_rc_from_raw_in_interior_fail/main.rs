#![feature(allocator_api)]
use std::alloc::Global;
use std::rc::Rc;

fn main() {
    let r: Rc<[u32; 16]> = Rc::new([1; 16]);
    let p: *const u32 = &r[4];
    let a = unsafe { Rc::from_raw_in(p, Global) };
    std::mem::forget(a);
}
