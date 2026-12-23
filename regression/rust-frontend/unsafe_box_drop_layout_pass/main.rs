// Dropping a box frees the layout of its type, which is the allocation's.
use std::alloc::{alloc, Layout};

fn main() {
    let from_raw: unsafe fn(*mut u64) -> Box<u64> = Box::from_raw;
    unsafe {
        let p = alloc(Layout::from_size_align(8, 8).unwrap()) as *mut u64;
        p.write(9);
        let b = from_raw(p);
        assert!(*b == 9);
    }
}
