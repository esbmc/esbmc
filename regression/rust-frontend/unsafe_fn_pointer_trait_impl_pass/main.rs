use std::alloc::{GlobalAlloc, Layout};

struct Null;

unsafe impl GlobalAlloc for Null {
    unsafe fn alloc(&self, _: Layout) -> *mut u8 {
        std::ptr::null_mut()
    }
    unsafe fn dealloc(&self, _: *mut u8, _: Layout) {}
}

fn main() {
    // The crate's own method of a library trait.
    let f: unsafe fn(&Null, Layout) -> *mut u8 = <Null as GlobalAlloc>::alloc;
    assert!(unsafe { f(&Null, Layout::new::<u8>()) }.is_null());
}
