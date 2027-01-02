fn main() {
    let src = [1u32, 2, 3, 4];
    let mut dst = [0u32; 3];
    unsafe { core::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr(), 4) };
    assert!(dst[0] == 1);
}
