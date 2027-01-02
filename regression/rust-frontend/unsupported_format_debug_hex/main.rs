fn main() {
    let s = format!("{:x?}", 10u8);
    assert!(s.len() == 1);
}
