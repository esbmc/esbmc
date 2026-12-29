fn main() {
    let x = esbmc::any_u8();
    let a = [1u8, x];
    let p = a.as_ptr();
    let s: &[u8] = unsafe { (|| std::slice::from_raw_parts(p, 2))() };
    assert!(s.len() == 2 && s[1] == x);
}
