// A box frees its memory with the layout of its type.
use std::alloc::{alloc, Layout};

fn main() {
    unsafe {
        let p = alloc(Layout::from_size_align(8, 16).unwrap()) as *mut u64;
        p.write(9);
        let b = Box::from_raw(p);
        assert!(*b == 9);
    }
}
