fn main() {
    let a = [1u8, 2];
    let p = a.as_ptr();
    // One element too many, never read.
    let s: &[u8] = unsafe { (|| std::slice::from_raw_parts(p, 3))() };
    assert!(s.len() == 3);
}
