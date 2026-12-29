fn main() {
    let mut s = String::from("abcd");
    std::mem::forget(s.drain(1..3));
    assert!(s == "abcd");
}
