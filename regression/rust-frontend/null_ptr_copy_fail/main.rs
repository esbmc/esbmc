#![allow(invalid_null_arguments)]
fn main() {
    let mut dst = [0u8; 4];
    let src: *const u8 = std::ptr::null();
    unsafe { std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), 2) };
}
