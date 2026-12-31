fn main() {
    let a: Vec<u16> = Vec::with_capacity(3);
    let mut b: Vec<u16> = vec![1, 2, 3];
    unsafe {
        a.as_ptr().cast_mut().write(9);
        // The copy may move bytes that were never written.
        std::ptr::copy_nonoverlapping(a.as_ptr(), b.as_mut_ptr(), 2);
        // Element 1 is initialised again before it is read.
        b.as_mut_ptr().add(1).write(5);
    }
    assert!(b[0] == 9 && b[1] == 5 && b[2] == 3);
}
