fn main() {
    let mut v: Vec<u8> = Vec::with_capacity(2);
    unsafe { v.set_len(2) };
    let s = unsafe { &*(&v[..] as *const [u8] as *const str) };
    assert!(s.rfind('a') != Some(5));
}
