// Swapping two `()` accesses no memory, so the pointers may dangle.
use std::ptr::{self, NonNull};

fn main() {
    let mut a = [(); 2];
    let end = unsafe { a.as_mut_ptr().add(2) };
    let dangling: NonNull<()> = NonNull::dangling();
    unsafe {
        ptr::swap(dangling.as_ptr(), end);
        ptr::swap(end, end);
    }
    assert!(a[0] == ());
}
