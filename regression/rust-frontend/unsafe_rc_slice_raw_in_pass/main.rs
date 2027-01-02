#![feature(allocator_api)]
use std::rc::Rc;

fn main() {
    let a: Rc<[u8]> = Rc::new([1, 2]);
    let (p, alloc) = Rc::into_raw_with_allocator(a);
    let a = unsafe { Rc::from_raw_in(p, alloc) };
    assert!(a.len() == 2);
}
