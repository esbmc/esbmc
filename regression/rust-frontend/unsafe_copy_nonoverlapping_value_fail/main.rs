fn main() {
    let src = [esbmc::any_u32(); 3];
    let mut dst = [0u32; 3];
    unsafe { core::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr(), 3) };
    assert!(dst[2] == src[1].wrapping_add(1));
}
