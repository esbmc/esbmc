// `alloc_zeroed` aligns its object as the layout asks and no more.
use std::alloc::{alloc_zeroed, Layout};
fn main() {
    unsafe {
        let p = alloc_zeroed(Layout::from_size_align(8, 2).unwrap()) as *const u32;
        assert!(*p == 0);
    }
}
