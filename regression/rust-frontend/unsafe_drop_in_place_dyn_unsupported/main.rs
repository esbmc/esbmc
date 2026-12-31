use std::ptr;

fn main() {
    let mut a = [1u32, 2, 3];
    let s: *mut [u32] = &mut a[..];
    unsafe { ptr::drop_in_place(s) };
}
