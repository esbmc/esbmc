fn main() {
    let b: &[u8] = &[82, 117];
    let s = unsafe { std::mem::transmute::<&[u8], &str>(b) };
    assert!(s.len() == 2);
}
