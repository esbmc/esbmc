fn main() {
    let mut a = [0u32; 2];
    unsafe { core::ptr::write_bytes(a.as_mut_ptr(), 1, 2) };
    assert!(a[1] == 1);
}
