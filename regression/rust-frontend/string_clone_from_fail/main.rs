fn main() {
    let s = String::from("ab");
    let mut t = String::from("xyz");
    t.clone_from(&s);
    assert!(t.len() == 2);
    assert!(t.as_bytes()[0] == b'x');
}
