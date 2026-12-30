fn main() {
    let s = Box::<[u32]>::new_zeroed_slice(3);
    let s = unsafe { s.assume_init() };
    assert!(s.len() == 3 && s[0] == 0 && s[2] == 0);
}
