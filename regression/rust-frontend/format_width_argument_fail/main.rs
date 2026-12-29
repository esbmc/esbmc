fn main() {
    let width = 4;
    let s = format!("ab{:>width$}", 7u8);
    assert!(s.as_bytes()[4] == b'7');
}
