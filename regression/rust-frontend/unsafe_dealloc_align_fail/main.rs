// esbmc#13034: the size matches the allocation's, the alignment does not.
use std::alloc::{alloc, dealloc, Layout};

fn main() {
    unsafe {
        let p = alloc(Layout::from_size_align(8, 32).unwrap());
        dealloc(p, Layout::from_size_align(8, 8).unwrap());
    }
}
