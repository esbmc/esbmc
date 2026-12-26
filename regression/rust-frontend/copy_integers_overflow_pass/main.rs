fn main() {
    let a = [1u32, 2, 3];
    let mut b = [0u32; 3];
    let n = esbmc::any_usize();
    esbmc::assume(n <= 3);
    unsafe { std::ptr::copy_nonoverlapping(a.as_ptr(), b.as_mut_ptr(), n) };
    assert!(n == 0 || b[0] == 1);
}
