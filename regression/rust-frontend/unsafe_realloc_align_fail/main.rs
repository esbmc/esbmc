use std::alloc::{alloc, dealloc, realloc, Layout};

fn main() {
    unsafe {
        let p = alloc(Layout::from_size_align(8, 4).unwrap());
        let q = realloc(p, Layout::from_size_align(8, 8).unwrap(), 16);
        dealloc(q, Layout::from_size_align(16, 8).unwrap());
    }
}
