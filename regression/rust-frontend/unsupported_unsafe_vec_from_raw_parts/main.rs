fn main() {
    let mut v: Vec<u32> = Vec::with_capacity(4);
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    let w = unsafe { Vec::from_raw_parts(p, 0, 4) };
    assert!(w.len() == 0);
}
