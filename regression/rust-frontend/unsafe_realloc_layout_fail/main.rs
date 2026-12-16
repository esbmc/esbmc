use std::alloc::{alloc, dealloc, realloc, Layout};

fn main() {
    unsafe {
        let p = alloc(Layout::new::<u32>());
        let q = realloc(p, Layout::new::<u64>(), 16);
        dealloc(q, Layout::from_size_align(16, 4).unwrap());
    }
}
