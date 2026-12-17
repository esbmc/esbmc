use std::alloc::{alloc, Layout};

fn main() {
    unsafe {
        let p = alloc(Layout::new::<u32>());
        *p = 1;
    }
}
