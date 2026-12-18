fn main() {
    let b: &[u8] = &[0xff, 0xfe];
    let s: &str = unsafe { core::mem::transmute::<&[u8], &str>(b) };
    assert!(s.len() == 2);
}
