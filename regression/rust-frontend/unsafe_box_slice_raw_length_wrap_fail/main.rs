// The bytes of 2^62 + 2 elements are those of 2, modulo 2^64.
fn main() {
    let a: Box<[u32]> = Box::new([1, 2]);
    let p = Box::into_raw(a) as *mut u32;
    let p = std::ptr::slice_from_raw_parts_mut(p, (1 << 62) + 2);
    drop(unsafe { Box::from_raw(p) });
}
