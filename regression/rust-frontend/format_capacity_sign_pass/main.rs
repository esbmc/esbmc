fn main() {
    let (t, n) = ("12345678", -1234567890i32);
    let s = String::from(t);
    let s = format!("{s}{n}");
    assert!(s == "12345678-1234567890");
    assert!(s.capacity() == 32);
}
