#![feature(allocator_api)]
use std::alloc::Global;
use std::rc::Rc;

fn main() {
    let a = Rc::new(esbmc::any_i64());
    let p = Rc::into_raw(a.clone());
    unsafe { Rc::decrement_strong_count_in(p, Global) };
    assert!(Rc::strong_count(&a) == 2);
}
