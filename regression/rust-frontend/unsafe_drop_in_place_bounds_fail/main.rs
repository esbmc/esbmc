use std::ptr;

fn main() {
    let mut a = [1u32, 2, 3];
    let p = a.as_mut_ptr();
    unsafe { ptr::drop_in_place(p.add(3)) };
}
