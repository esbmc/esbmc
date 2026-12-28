fn main() {
    let b = Box::into_raw(Box::new([1u32, 2]));
    let p = b as *const u32;
    let q = unsafe { p.add(1) };
    drop(unsafe { Box::from_raw(b) });
    let d = unsafe { q.offset_from(p) };
    assert!(d == 1);
}
