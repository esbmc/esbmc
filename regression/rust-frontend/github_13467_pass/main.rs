fn main() {
    let s = format!("a{}", 1u8);
    assert!(s.len() == 2);
}
