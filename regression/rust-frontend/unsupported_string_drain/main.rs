fn main() {
    let mut s = String::from("abcd");
    s.drain(1..3);
    assert!(s == "ad");
}
