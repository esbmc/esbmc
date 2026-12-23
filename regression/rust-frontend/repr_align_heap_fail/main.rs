// The allocator promises the layout's alignment and no more.
use std::alloc::{alloc, dealloc, Layout};
fn main() {
    let layout = Layout::from_size_align(4, 32).unwrap();
    unsafe {
        let p = alloc(layout);
        assert!(p as usize % 32 == 0);
        assert!(p as usize % 64 == 0);
        dealloc(p, layout);
    }
}
