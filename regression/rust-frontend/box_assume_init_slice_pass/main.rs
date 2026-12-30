fn main() {
    let x = esbmc::any_u16();
    let mut s = Box::<[u16]>::new_uninit_slice(2);
    s[0].write(x);
    s[1].write(7);
    let mut s = unsafe { s.assume_init() };
    assert!(s.len() == 2 && s[0] == x && s[1] == 7);
    s[1] = x;
    assert!(s[0] == s[1]);
}
