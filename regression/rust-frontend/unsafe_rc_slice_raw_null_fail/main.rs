use std::rc::Rc;

fn main() {
    let p = std::ptr::slice_from_raw_parts(std::ptr::null::<u8>(), 2);
    unsafe { Rc::increment_strong_count(p) };
}
