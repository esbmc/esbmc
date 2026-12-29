fn main() {
    let mut s = String::from("ab");
    s.push_str("cd");
    assert!(s.len() == 4);
    assert!(s.as_bytes()[2] == b'c' && s.as_bytes()[3] == b'd');
}
