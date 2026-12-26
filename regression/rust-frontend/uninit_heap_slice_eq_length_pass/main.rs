fn main() {
    let mut v: Vec<u8> = Vec::with_capacity(2);
    unsafe {
        v.as_mut_ptr().write(1);
        v.set_len(2);
    }
    // Slices of different lengths are not read.
    let s = v[..] == [1u8][..];
    assert!(!s);
}
