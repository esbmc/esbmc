use std::ptr::NonNull;

fn main() {
    let mut a = [10u16, 20, 30];
    let i: usize = esbmc::any_usize();
    esbmc::assume(i < 3);
    let base = NonNull::new(a.as_mut_ptr()).unwrap();
    let p = unsafe { base.add(i) };
    let q = unsafe { base.add(2 - i) };
    let (x, y) = (a[i], a[2 - i]);
    unsafe { p.swap(q) };
    assert!(a[i] == y);
    assert!(a[2 - i] == x);
}
