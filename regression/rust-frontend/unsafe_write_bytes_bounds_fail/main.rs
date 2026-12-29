fn main() {
    let mut a = [0u32; 3];
    unsafe { core::ptr::write_bytes(a.as_mut_ptr(), 0, 4) };
    assert!(a[0] == 0);
}
