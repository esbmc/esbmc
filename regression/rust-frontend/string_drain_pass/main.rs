fn main() {
    let c = esbmc::any_u8();
    esbmc::assume(c < 128);
    let mut s = String::from("a");
    s.push(c as char);
    s.push_str("bcd");
    let mut it = s.drain(1..3);
    assert!(it.as_str().len() == 2);
    assert!(it.next() == Some(c as char));
    assert!(it.as_str() == "b");
    assert!(it.next() == Some('b'));
    assert!(it.next().is_none());
    drop(it);
    assert!(s == "acd");
    s.push('e');
    assert!(s == "acde");
}
