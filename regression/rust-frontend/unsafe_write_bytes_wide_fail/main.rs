fn main() {
    let mut a = [0u16; 2];
    unsafe { core::ptr::write_bytes(a.as_mut_ptr(), 0xab, 2) };
    assert!(a[0] == 0x00ab);
}
