fn main() {
    let parts = ["a\u{e9}", "", "bc"];
    let s = parts.concat();
    assert!(s == "a\u{e9}bc");
    assert!(s.capacity() >= s.len());
    let none: [&str; 0] = [];
    assert!(none.concat().is_empty());
    assert!([String::from("x"), String::from("yz")].concat() == "xyz");
}
