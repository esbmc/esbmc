fn main() {
    let s = format!("{:é>3}", 7u8);
    assert!(s.len() == 5);
}
