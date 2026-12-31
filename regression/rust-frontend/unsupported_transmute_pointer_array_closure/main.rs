fn main() {
    let p: [*const u8; 1] = [std::ptr::null()];
    // The closure itself has no `unsafe` block; a null reference is undefined.
    let r: [&u8; 1] = unsafe { (|| std::mem::transmute(p))() };
    assert!(r.len() == 1);
}
