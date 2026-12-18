fn main() {
    let mut s = String::from("ab");
    s.push('c');
    assert!(s.len() == 3);
    assert!(s.as_bytes()[2] == b'c');
    assert!(s.pop() == Some('c'));
    assert!(s.len() == 2);
}
