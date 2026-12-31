fn main() {
    let mut a = [1u8, 2, 3, 4];
    let p = a.as_mut_ptr();
    unsafe { core::ptr::copy(p as *const u8, p.add(1), 4) };
    assert!(a[0] == 1);
}
