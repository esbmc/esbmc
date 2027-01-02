// A layout of alignment 1 does not align the allocation for a u32.
use std::alloc::{alloc, Layout};
fn main() {
    let x = esbmc::any_u32();
    unsafe {
        let p = alloc(Layout::from_size_align_unchecked(4, 1)) as *mut u32;
        p.write(x);
        assert!(*p == x);
    }
}
