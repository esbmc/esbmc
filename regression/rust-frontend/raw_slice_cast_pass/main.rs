fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8()];
    let p = &a[..] as *const [u8] as *const [i8];
    let s = unsafe { &*p };
    assert!(s.len() == 2);
    assert!(s[1] == a[1] as i8);
}
