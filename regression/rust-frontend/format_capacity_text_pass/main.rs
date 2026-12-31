fn main() {
    let n = 7u8;
    assert!(format!("").capacity() == 0);
    assert!(format!("abc").capacity() == 3);
    assert!(format!("{n}abcdefghij").capacity() == 16);
    assert!(format!("{n}0123456789abcdef").capacity() == 32);
}
