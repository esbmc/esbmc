use std::ptr;

fn main() {
    let mut a = [1u32, 2, 3];
    let p = a.as_mut_ptr();
    unsafe { ptr::swap(p, p.add(3)) };
}
