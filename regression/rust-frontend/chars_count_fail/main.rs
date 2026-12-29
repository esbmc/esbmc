fn main() {
    let s = "a\u{e9}\u{20ac}!z";
    assert!(s.chars().count() == 8);
}
