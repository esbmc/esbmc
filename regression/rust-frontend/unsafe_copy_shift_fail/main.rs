fn main() {
    let src = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let mut dst = [0u8; 3];
    unsafe { core::ptr::copy_nonoverlapping(src.as_ptr().add(1), dst.as_mut_ptr(), 2) };
    assert!(dst[0] == src[0]);
}
