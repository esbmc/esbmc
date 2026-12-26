fn main() {
    let mut v: Vec<u32> = Vec::with_capacity(2);
    unsafe {
        v.as_mut_ptr().write(1);
        v.set_len(2);
    }
    // The first elements differ, but all must be initialised.
    let s = v[..] == [9u32, 2][..];
    assert!(!s);
}
