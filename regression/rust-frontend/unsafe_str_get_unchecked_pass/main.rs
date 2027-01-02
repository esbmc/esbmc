fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 0x80);
    let mut text = String::from("\u{e9}ab");
    let end = if x == 3 { 3 } else { 2 };
    unsafe {
        assert!(text.get_unchecked(..end).len() == end);
        assert!(text.get_unchecked(2..=2) == "a");
        assert!(text.get_unchecked(4..).is_empty());
        text.get_unchecked_mut(2..).make_ascii_uppercase();
    }
    assert!(text.as_bytes() == [0xc3, 0xa9, b'A', b'B']);
}
