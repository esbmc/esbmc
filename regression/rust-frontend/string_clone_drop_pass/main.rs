fn main() {
    let s = String::from("ab");
    let t = s.clone();
    drop(s);
    assert!(t.as_bytes()[1] == b'b');
}
