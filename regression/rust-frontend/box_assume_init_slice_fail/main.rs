fn main() {
    let mut s = Box::<[u16]>::new_uninit_slice(2);
    s[0].write(esbmc::any_u16());
    s[1].write(7);
    let s = unsafe { s.assume_init() };
    assert!(s[0] != 9);
}
