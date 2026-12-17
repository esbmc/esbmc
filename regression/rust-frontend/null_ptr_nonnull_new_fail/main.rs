use std::ptr::NonNull;

fn main() {
    let q: *mut u32 = std::ptr::null_mut();
    assert!(NonNull::new(q).is_some());
}
