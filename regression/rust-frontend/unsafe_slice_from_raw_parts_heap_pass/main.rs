use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::slice;

fn main() {
    let layout = Layout::from_size_align(32, 8).unwrap();
    unsafe {
        let p = alloc_zeroed(layout);
        *p.add(16) = 5;
        let lo = slice::from_raw_parts(p, 16);
        let hi = slice::from_raw_parts_mut(p.add(16), 16);
        assert!(lo[15] == 0 && hi[0] == 5 && hi.len() == 16);
        hi[15] = 3;
        assert!(*p.add(31) == 3);
        dealloc(p, layout);
    }
}
