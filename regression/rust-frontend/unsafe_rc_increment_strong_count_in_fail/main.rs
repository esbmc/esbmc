#![feature(allocator_api)]
use std::alloc::Global;
use std::rc::Rc;

fn main() {
    let a = Rc::new(esbmc::any_i64());
    unsafe { Rc::increment_strong_count_in(Rc::as_ptr(&a), Global) };
    assert!(Rc::strong_count(&a) == 1);
}
