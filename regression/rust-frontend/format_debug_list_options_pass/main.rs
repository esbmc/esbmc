fn main() {
    let s = format!("{:03?}", [1u8, 20]);
    assert!(s == "[001, 020]");
    let s = format!("{:>4?}", [7u8]);
    assert!(s == "[   7]");
}
