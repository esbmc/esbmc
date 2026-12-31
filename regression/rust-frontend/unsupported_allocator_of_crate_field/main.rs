#![feature(allocator_api)]
use std::alloc::{AllocError, Allocator, Global, Layout};
use std::ptr::NonNull;

struct Full;
impl Drop for Full {
    fn drop(&mut self) {
        panic!()
    }
}
unsafe impl Allocator for Full {
    fn allocate(&self, _: Layout) -> Result<NonNull<[u8]>, AllocError> {
        Err(AllocError)
    }
    unsafe fn deallocate(&self, p: NonNull<u8>, layout: Layout) {
        unsafe { Global.deallocate(p, layout) }
    }
}

struct Buffer {
    _bytes: Vec<u8, Full>,
}
const EMPTY: Buffer = Buffer { _bytes: Vec::new_in(Full) };

// Fails natively: the allocator is dropped.
fn main() {
    let _buffer = EMPTY;
}
