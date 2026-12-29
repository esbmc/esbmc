fn main() {
    let width = 4;
    let s = format!("{:>width$}", 7u8);
    assert!(s.len() == 4);
}
