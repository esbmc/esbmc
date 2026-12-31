fn main() {
    let n = esbmc::any_u8() as usize;
    let mut text = String::from("ab");
    assert!(text.try_reserve(n).is_ok());
    assert!(text.capacity() >= 2 + n);
    assert!(text == "ab");
}
