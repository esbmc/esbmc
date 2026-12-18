fn main() {
    let mut s = String::from("ab");
    s.push_str("cd");
    assert!(s.as_bytes()[3] == b'e');
}
