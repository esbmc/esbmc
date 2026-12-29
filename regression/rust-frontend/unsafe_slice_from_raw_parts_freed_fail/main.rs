use std::alloc::{alloc, dealloc, Layout};
use std::slice;

fn main() {
    let layout = Layout::from_size_align(8, 1).unwrap();
    unsafe {
        let p = alloc(layout);
        *p = 1;
        dealloc(p, layout);
        let s = slice::from_raw_parts(p, 4);
        assert!(s.len() == 4);
    }
}
