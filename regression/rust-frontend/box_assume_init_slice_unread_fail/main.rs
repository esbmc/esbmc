fn main() {
    let mut s = Box::<[u16]>::new_uninit_slice(3);
    s[0].write(1);
    s[1].write(2);
    let s = unsafe { s.assume_init() };
    assert!(s[0] == 1 && s[1] == 2);
}
