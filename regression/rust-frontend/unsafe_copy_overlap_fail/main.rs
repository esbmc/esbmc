fn main() {
    let mut a = [esbmc::any_u8(), 2, 3, 4];
    let p = a.as_mut_ptr();
    unsafe { core::ptr::copy_nonoverlapping(p as *const u8, p.add(1), 2) };
    assert!(a[1] == a[1]);
}
