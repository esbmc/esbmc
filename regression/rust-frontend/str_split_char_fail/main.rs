fn main() {
    let mut it = "a,bc".split(',');
    assert!(it.next() == Some("a"));
    assert!(it.next() == Some("b"));
}
