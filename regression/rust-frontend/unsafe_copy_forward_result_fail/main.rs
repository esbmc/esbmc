fn main() {
    let mut a = [1u8, 2, 3, 4, 5];
    let p = a.as_mut_ptr();
    unsafe { core::ptr::copy(p as *const u8, p.add(1), 4) };
    assert!(a == [1, 1, 1, 1, 1]);
}
