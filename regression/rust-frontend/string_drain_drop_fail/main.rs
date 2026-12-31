fn main() {
    let mut s = String::from("abcd");
    let first = s.drain(1..3).next();
    assert!(first == Some('b'));
    assert!(s == "abcd");
}
