fn main() {
    let mut v: Vec<Option<&u32>> = Vec::with_capacity(2);
    unsafe {
        v.as_mut_ptr().write(None);
        v.set_len(1);
    }
    let none = v[0].is_none();
    assert!(none);
}
