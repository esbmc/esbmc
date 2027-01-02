fn main() {
    let mut s = String::from("abcd");
    s.drain(1..3);
    assert!(s == "ad");
    s.drain(1..1);
    assert!(s == "ad");
    s.drain(..);
    assert!(s.is_empty());
}
