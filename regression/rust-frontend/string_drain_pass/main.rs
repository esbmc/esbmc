fn main() {
    let mut s = String::from("apbcd");
    let mut it = s.drain(1..3);
    assert!(it.as_str() == "pb");
    assert!(it.next() == Some('p'));
    assert!(it.as_str() == "b");
    assert!(it.next() == Some('b'));
    assert!(it.next().is_none());
    drop(it);
    assert!(s == "acd");
    s.push('e');
    assert!(s == "acde");
}
