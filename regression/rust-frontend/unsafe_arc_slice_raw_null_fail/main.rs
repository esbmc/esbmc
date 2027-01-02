use std::sync::Arc;

fn main() {
    let p = std::ptr::slice_from_raw_parts(std::ptr::null::<u8>(), 2);
    unsafe { Arc::increment_strong_count(p) };
}
