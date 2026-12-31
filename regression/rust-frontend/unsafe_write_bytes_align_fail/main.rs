fn main() {
    let mut a = [0u8; 8];
    let p = unsafe { &raw mut a[1] } as *mut u32;
    unsafe { core::ptr::write_bytes(p, 0, 1) };
    assert!(a[1] == 0);
}
