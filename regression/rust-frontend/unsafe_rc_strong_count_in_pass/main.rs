#![feature(allocator_api)]
use std::alloc::Global;
use std::rc::Rc;

fn main() {
    let x = esbmc::any_i64();
    let (p, alloc) = Rc::into_raw_with_allocator(Rc::new(x));
    unsafe { Rc::increment_strong_count_in(p, Global) };
    let a = unsafe { Rc::from_raw_in(p, alloc) };
    assert!(Rc::strong_count(&a) == 2);
    unsafe { Rc::decrement_strong_count_in(p, Global) };
    assert!(Rc::strong_count(&a) == 1 && *a == x);
}
