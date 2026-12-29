use std::ptr;

fn main() {
    let mut a = [1u8, 2, 3];
    unsafe { ptr::write_volatile(a.as_mut_ptr().add(3), 0) };
}
