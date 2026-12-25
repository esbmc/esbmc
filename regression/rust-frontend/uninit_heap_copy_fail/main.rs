fn main() {
    let a: Vec<u16> = Vec::with_capacity(3);
    let mut b: Vec<u16> = vec![1, 2, 3];
    let k = esbmc::any_usize();
    esbmc::assume(k < 3);
    unsafe {
        a.as_ptr().cast_mut().write(9);
        // The copy may move bytes that were never written.
        std::ptr::copy_nonoverlapping(a.as_ptr(), b.as_mut_ptr(), 2);
    }
    let x = b[k];
    assert!(x == x);
}
