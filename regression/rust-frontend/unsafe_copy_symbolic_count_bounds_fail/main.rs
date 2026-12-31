fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n <= 65);
    let src = [1u8; 64];
    let mut dst = [0u8; 64];
    unsafe { core::ptr::copy(src.as_ptr(), dst.as_mut_ptr(), n) };
    assert!(dst[0] <= 1);
}
