fn main() {
    let s = "abc";
    assert!(s[1..].len() == 2);
    assert!(&s[1..] == "bc");
    assert!(&s[..2] == "ab");
    assert!(&s[1..2] == "b");
    let t = "a\u{e9}z";
    assert!(&t[1..3] == "\u{e9}");
    assert!(&t[3..] == "z");
}
