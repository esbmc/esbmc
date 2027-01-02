fn main() {
    let p = std::ptr::slice_from_raw_parts_mut(2 as *mut u32, 0);
    drop(unsafe { Box::from_raw(p) });
}
