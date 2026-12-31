fn main() {
    let bytes = [1u8, 2, 3];
    let p = std::ptr::slice_from_raw_parts(bytes.as_ptr(), 4);
    let s = unsafe { &*p };
    assert!(s.len() == 4);
}
