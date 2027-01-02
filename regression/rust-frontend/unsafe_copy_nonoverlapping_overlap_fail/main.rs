fn main() {
    let mut a = [1u8, 2, 3, 4];
    let p = &raw mut a;
    let src = p as *const u8;
    let dst = unsafe { &raw mut a[1] };
    unsafe { core::ptr::copy_nonoverlapping(src, dst, 2) };
    assert!(a[1] == 1);
}
