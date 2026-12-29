use std::alloc::{alloc_zeroed, dealloc, Layout};

fn main() {
    let layout = Layout::from_size_align(0, 4).unwrap();
    unsafe {
        let p = alloc_zeroed(layout);
        dealloc(p, layout);
    }
}
