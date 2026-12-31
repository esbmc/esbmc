use std::alloc::{GlobalAlloc, Layout, System};
use std::ptr::null_mut;

struct Failing<A>(A);
unsafe impl<A: GlobalAlloc> GlobalAlloc for Failing<A> {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() == 123 {
            return null_mut();
        }
        unsafe { self.0.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { self.0.dealloc(ptr, layout) }
    }
}

// Fails natively: the allocator refuses the reservation.
fn main() {
    #[global_allocator]
    static GLOBAL: Failing<System> = Failing(System);

    let mut v: Vec<u8> = Vec::new();
    assert!(v.try_reserve_exact(123).is_ok());
}
