fn main() {
    let mut v: Vec<u8> = Vec::with_capacity(2);
    unsafe {
        v.as_mut_ptr().write(7);
        v.set_len(1);
    }
    let b = v[0];
    assert!(b == 7);
}
