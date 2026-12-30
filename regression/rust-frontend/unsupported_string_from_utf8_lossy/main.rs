fn main() {
    let s = String::from_utf8_lossy(&[b'a', 0xFF]);
    assert!(s.len() == 4);
}
