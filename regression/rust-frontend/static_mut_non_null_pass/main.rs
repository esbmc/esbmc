use std::ptr::NonNull;
static mut HEAD: NonNull<u32> = NonNull::dangling();
fn main() {
    let mut x = esbmc::any_u32();
    let before = unsafe { HEAD.addr().get() };
    unsafe { HEAD = NonNull::from(&mut x) };
    let read = unsafe { *HEAD.as_ptr() };
    assert!(before == 4 && read == x);
}
