fn main() {
    let a = [1u8, 2, 3];
    // Five elements over a three-element array.
    let p: *const [u8] = core::ptr::slice_from_raw_parts(a.as_ptr(), 5);
    let r = unsafe { p.as_ref().unwrap() };
    assert!(r.len() == 5);
}
