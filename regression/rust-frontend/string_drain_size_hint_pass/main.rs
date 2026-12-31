fn main() {
    let mut s = String::from("abcdef");
    let mut it = s.drain(1..6);
    assert!(it.size_hint() == (2, Some(5)));
    it.next();
    assert!(it.size_hint() == (1, Some(4)));
}
