fn main() {
    let src = [esbmc::any_u32(); 2];
    let mut dst = [0u32; 3];
    unsafe { core::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr(), 3) };
    assert!(dst[0] == src[0]);
}
