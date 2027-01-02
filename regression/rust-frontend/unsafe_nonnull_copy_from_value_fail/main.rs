use std::ptr::NonNull;

fn main() {
    let mut src = [7u8];
    let mut dst = [0u8];
    let s = NonNull::new(src.as_mut_ptr()).unwrap();
    let d = NonNull::new(dst.as_mut_ptr()).unwrap();
    unsafe { d.copy_from(s, 1) };
    assert!(dst[0] == 0);
}
