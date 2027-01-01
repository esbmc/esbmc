#![feature(allocator_api)]
// The size and offset are those of an `Rc<u64>` allocation, the alignment is not.
use std::alloc::{alloc, Global, Layout};
use std::rc::Rc;

fn main() {
    unsafe {
        let p = alloc(Layout::from_size_align(24, 16).unwrap()) as *mut u64;
        p.write(1);
        p.add(1).write(1);
        p.add(2).write(9);
        let r = Rc::from_raw_in(p.add(2) as *const u64, Global);
        assert!(*r == 9);
    }
}
