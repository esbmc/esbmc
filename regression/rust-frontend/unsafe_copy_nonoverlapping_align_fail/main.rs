fn main() {
    let src = [0u8; 8];
    let mut dst = [0u32; 1];
    let p = unsafe { &raw const src[1] } as *const u32;
    unsafe { core::ptr::copy_nonoverlapping(p, dst.as_mut_ptr(), 1) };
    assert!(dst[0] == 0);
}
