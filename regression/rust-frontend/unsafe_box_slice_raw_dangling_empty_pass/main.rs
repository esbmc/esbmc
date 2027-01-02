// A slice of no bytes owns no memory: any aligned address that is not null will do.
fn main() {
    let p = std::ptr::slice_from_raw_parts_mut(8 as *mut u32, 0);
    let b = unsafe { Box::from_raw(p) };
    assert!(b.is_empty());
}
