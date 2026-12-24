use std::alloc::{dealloc, Layout};

fn main() {
    let p = Box::into_raw(Box::new(7u32));
    unsafe {
        dealloc(p as *mut u8, Layout::from_size_align(4, 1).unwrap());
    }
}
