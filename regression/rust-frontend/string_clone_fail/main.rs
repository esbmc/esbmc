fn main() {
    let mut s = String::from("ab");
    let t = s.clone();
    s.remove(0);
    assert!(t.as_bytes()[0] == b'b');
}
