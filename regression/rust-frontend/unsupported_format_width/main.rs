fn main() {
    let s = format!("{:>4}", 7u8);
    assert!(s.len() == 4);
}
