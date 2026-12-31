// Dropping a box frees the layout of its type, which is the allocation's.
use std::alloc::{alloc, Layout};

fn main() {
    let mut b = Box::new(1u64);
    unsafe {
        let p = alloc(Layout::from_size_align(8, 8).unwrap()) as *mut u64;
        p.write(9);
        let slot = &mut b as *mut Box<u64> as *mut *mut u64;
        drop(Box::from_raw(slot.read()));
        slot.write(p);
    }
    assert!(*b == 9);
}
