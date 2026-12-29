fn main() {
    let mut a = [1u32, 2];
    let p = &raw mut a as *mut u32;
    unsafe { core::ptr::swap_nonoverlapping(p, p.add(1), 1) };
    assert!(a[0] == 2);
}
