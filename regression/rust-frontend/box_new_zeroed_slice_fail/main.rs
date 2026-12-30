fn main() {
    let s = Box::<[u32]>::new_zeroed_slice(3);
    let s = unsafe { s.assume_init() };
    assert!(s[2] != 0);
}
