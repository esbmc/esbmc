fn main() {
    let src = [esbmc::any_u8(); 100];
    let mut dst = [0u8; 100];
    unsafe { core::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr(), 100) };
    assert!(dst[99] == src[99]);
}
