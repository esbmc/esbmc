fn main() {
    let p = std::ptr::slice_from_raw_parts_mut(std::ptr::null_mut::<u32>(), 0);
    drop(unsafe { Box::from_raw(p) });
}
