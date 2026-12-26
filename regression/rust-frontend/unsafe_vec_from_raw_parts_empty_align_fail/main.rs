fn main() {
    let p = 2 as *mut u32;
    let w = unsafe { Vec::from_raw_parts(p, 0, 0) };
    assert!(w.as_slice().len() == w.len());
}
