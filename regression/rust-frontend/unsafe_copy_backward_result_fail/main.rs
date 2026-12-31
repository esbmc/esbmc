fn main() {
    let mut b = [1u8, 2, 3, 4, 5];
    let q = b.as_mut_ptr();
    unsafe { core::ptr::copy(q.add(1) as *const u8, q, 4) };
    assert!(b == [2, 2, 2, 2, 5]);
}
