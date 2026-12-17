use std::ptr::NonNull;

fn main() {
    let q: *mut u32 = std::ptr::null_mut();
    let _n = unsafe { NonNull::new_unchecked(q) };
}
