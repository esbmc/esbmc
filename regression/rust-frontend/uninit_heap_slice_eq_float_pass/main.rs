fn main() {
    let mut v: Vec<f32> = Vec::with_capacity(2);
    unsafe {
        v.as_mut_ptr().write(1.0);
        v.set_len(2);
    }
    // Floats are compared one by one, up to the first difference.
    let s = v[..] == [9.0f32, 2.0][..];
    assert!(!s);
}
