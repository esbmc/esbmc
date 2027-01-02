use std::ptr;

fn main() {
    let mut a = [1u32, 2];
    let p = a.as_mut_ptr();
    unsafe { ptr::swap(p, p.add(1)) };
    assert!(a[0] == 1);
}
