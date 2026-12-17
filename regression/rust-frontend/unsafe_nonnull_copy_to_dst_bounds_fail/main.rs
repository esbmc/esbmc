use std::ptr::NonNull;

fn main() {
    let mut src = [1u32, 2, 3, 4];
    let mut dst = [0u32; 3];
    let s = NonNull::new(src.as_mut_ptr()).unwrap();
    let d = NonNull::new(dst.as_mut_ptr()).unwrap();
    unsafe { s.copy_to(d, 4) };
    assert!(dst[0] == 1);
}
