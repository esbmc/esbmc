fn main() {
    let mut v: Vec<u8> = Vec::with_capacity(2);
    unsafe {
        v.as_mut_ptr().write(1);
        v.set_len(2);
    }
    // The first bytes differ, but all must be initialised.
    let s = v[..] < [9u8, 2][..];
    assert!(s);
}
