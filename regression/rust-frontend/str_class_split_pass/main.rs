fn main() {
    let mut parts = "é½b".split(char::is_numeric);
    assert!(parts.next() == Some("é"));
    assert!(parts.next() == Some("b"));
    assert!(parts.next() == None);
}
