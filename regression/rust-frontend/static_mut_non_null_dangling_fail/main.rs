use std::ptr::NonNull;
static mut HEAD: NonNull<u32> = NonNull::dangling();
fn main() {
    assert!(unsafe { *HEAD.as_ptr() } < 9);
}
