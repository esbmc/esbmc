use std::ptr;

fn main() {
    let mut a = [1u8, 2, 3];
    let i: usize = esbmc::any_usize();
    esbmc::assume(i < 3);
    let old = a[i];
    let v: u8 = esbmc::any_u8();
    let r = unsafe { ptr::replace(a.as_mut_ptr().add(i), v) };
    assert!(r == old);
    assert!(a[i] == v);
}
