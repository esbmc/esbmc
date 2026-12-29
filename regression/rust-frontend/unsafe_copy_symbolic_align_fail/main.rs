fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n >= 1 && n <= 4);
    let src = [1u32; 8];
    let mut dst = [0u32; 8];
    let d = dst.as_mut_ptr() as *mut u8;
    // One byte into a u32 array: misaligned for u32.
    unsafe { core::ptr::copy(src.as_ptr(), d.add(1) as *mut u32, n) };
    assert!(dst[0] <= 1);
}
