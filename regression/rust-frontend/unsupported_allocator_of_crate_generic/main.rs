#![feature(allocator_api)]
use std::alloc::{AllocError, Allocator, Global, Layout};
use std::ptr::NonNull;

// Has room for nothing.
struct Full;
unsafe impl Allocator for Full {
    fn allocate(&self, _: Layout) -> Result<NonNull<[u8]>, AllocError> {
        Err(AllocError)
    }
    unsafe fn deallocate(&self, p: NonNull<u8>, layout: Layout) {
        unsafe { Global.deallocate(p, layout) }
    }
}

// Fails natively: the allocator returns an error.
fn room<A: Allocator>(allocator: A) -> bool {
    let mut v = Vec::<u8, A>::new_in(allocator);
    v.try_reserve(4).is_ok()
}

fn main() {
    assert!(room(Full));
}
