fn main() {
    let (t, n) = ("12345678", -1234567890i32);
    let s = String::from(t);
    assert!(format!("{s}{n}").capacity() == 19);
}
