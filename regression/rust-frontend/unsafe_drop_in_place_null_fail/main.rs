use std::ptr;

fn main() {
    let p: *mut u32 = ptr::null_mut();
    unsafe { ptr::drop_in_place(p) };
}
