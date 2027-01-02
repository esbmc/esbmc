use std::alloc::{alloc, alloc_zeroed, dealloc, realloc, Layout};

fn main() {
    unsafe {
        let a = alloc(Layout::new::<u32>());
        *a = 1;
        dealloc(a, Layout::new::<u32>());
        let b = alloc_zeroed(Layout::new::<u16>());
        let c = realloc(b, Layout::new::<u16>(), 8);
        dealloc(c, Layout::from_size_align(8, 2).unwrap());
    }
}
