fn main() {
    let mut s = String::from("x\u{e9}y\u{20ac}z");
    let mut it = s.drain(1..7);
    assert!(it.next_back() == Some('\u{20ac}'));
    assert!(it.next() == Some('\u{e9}'));
    assert!(it.as_str() == "y");
    drop(it);
    assert!(s == "xz");
}
