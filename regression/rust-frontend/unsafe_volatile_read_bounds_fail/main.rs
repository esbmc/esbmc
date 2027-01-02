use std::ptr;

fn main() {
    let a = [1u8, 2, 3];
    let _ = unsafe { ptr::read_volatile(a.as_ptr().add(3)) };
}
