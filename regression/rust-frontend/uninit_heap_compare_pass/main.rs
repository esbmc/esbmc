fn main() {
    let mut v: Vec<u8> = Vec::with_capacity(2);
    unsafe {
        v.as_mut_ptr().write(1);
        v.as_mut_ptr().add(1).write(2);
        v.set_len(2);
    }
    let less = v[..] < [1u8, 3][..];
    assert!(less);
}
