fn main() {
    let a = [1u32, 2, 3];
    let mut b = [0u32; 3];
    // The number of bytes wraps around to 0.
    unsafe { std::ptr::copy_nonoverlapping(a.as_ptr(), b.as_mut_ptr(), 1 << 62) };
}
