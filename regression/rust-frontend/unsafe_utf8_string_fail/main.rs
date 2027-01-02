fn main() {
    let text = unsafe { String::from_utf8_unchecked(vec![b'a', esbmc::any_u8()]) };
    assert!(text.len() == 2);
}
