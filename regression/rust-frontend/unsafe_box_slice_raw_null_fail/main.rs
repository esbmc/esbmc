fn main() {
    let p = std::ptr::slice_from_raw_parts_mut(std::ptr::null_mut::<u8>(), 2);
    drop(unsafe { Box::from_raw(p) });
}
