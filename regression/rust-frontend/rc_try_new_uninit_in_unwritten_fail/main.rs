#![feature(allocator_api)]
use std::alloc::Global;
use std::rc::Rc;

fn main() {
    let a = Rc::<u32>::try_new_uninit_in(Global).unwrap();
    let a = unsafe { a.assume_init() };
    assert!(Rc::strong_count(&a) == 1);
}
