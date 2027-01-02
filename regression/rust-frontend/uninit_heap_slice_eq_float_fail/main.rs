fn main() {
    let mut v: Vec<f32> = Vec::with_capacity(2);
    unsafe {
        v.as_mut_ptr().write(1.0);
        v.set_len(2);
    }
    // The first elements are equal, so the second ones are read.
    let s = v[..] == [1.0f32, 2.0][..];
    assert!(s == s);
}
