use std::ptr;

fn main() {
    let mut a = [1u8, 2, 3];
    let _ = unsafe { ptr::replace(a.as_mut_ptr().add(3), 0) };
}
