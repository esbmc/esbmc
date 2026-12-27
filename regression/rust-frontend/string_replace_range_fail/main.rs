fn main() {
    let mut s = String::from("a\u{e9}b");
    s.replace_range(1..3, "wxyz");
    assert!(s == "awxyzb");
    s.replace_range(..=3, "\u{20ac}");
    assert!(s == "\u{20ac}zb");
    s.replace_range(3..3, "-");
    s.replace_range(4.., "end");
    assert!(s == "\u{20ac}-zend");
    s.replace_range(.., "");
    assert!(s.is_empty());
}
