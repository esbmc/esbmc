fn main() {
    let n = esbmc::any_usize();
    // No byte is read, whatever the length.
    let p = std::ptr::slice_from_raw_parts(std::ptr::NonNull::<()>::dangling().as_ptr(), n);
    let s = unsafe { &*p };
    assert!(s.len() == n);
}
