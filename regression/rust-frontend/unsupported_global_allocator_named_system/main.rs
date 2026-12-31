mod std {
    pub mod alloc {
        pub struct System;
    }
}
use self::std::alloc::System;
use ::std::alloc::{GlobalAlloc, Layout};
use ::std::ptr::null_mut;

unsafe impl GlobalAlloc for System {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() == 123 {
            return null_mut();
        }
        unsafe { ::std::alloc::System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { ::std::alloc::System.dealloc(ptr, layout) }
    }
}
#[global_allocator]
static GLOBAL: System = System;

// Fails natively: the allocator refuses the reservation.
fn main() {
    let mut v: Vec<u8> = Vec::new();
    assert!(v.try_reserve_exact(123).is_ok());
}
