// A box frees its memory with the layout of its contents.
use std::alloc::{alloc, Layout};

fn main() {
    unsafe {
        let p = alloc(Layout::from_size_align(16, 16).unwrap()) as *mut u64;
        p.write(9);
        p.add(1).write(9);
        let b = Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, 2));
        assert!(b[1] == 9);
    }
}
