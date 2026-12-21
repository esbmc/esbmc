fn main() {
    // 5 chars in 8 bytes: u+00e9 and u+20ac are multibyte.
    let s = "a\u{e9}\u{20ac}!z";
    assert!(s.chars().count() == 5);
    assert!(s.len() == 8);
    let empty = "";
    assert!(empty.chars().count() == 0);
    // 64 bytes, long enough for the word-at-a-time path of count_chars.
    let long = "0123456789abcdef0123456789abcdef\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}";
    assert!(long.len() == 64);
    assert!(long.chars().count() == 48);
}
