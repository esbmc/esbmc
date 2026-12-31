fn main() {
    let s: Box<str> = Box::from("ab");
    assert!(s.len() == 2);
    let b: Box<[u8]> = s.into();
    assert!(b.len() == 2 && b[1] == b'b');
}
