fn main() {
    let mut s = String::from("abcd");
    assert!(s.drain(..3).last() == Some('c'));
    assert!(s == "d");
}
