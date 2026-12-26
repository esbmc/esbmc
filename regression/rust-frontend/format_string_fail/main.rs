fn main() {
    let (t, n) = ("a", 12u8);
    let s = format!("{t}-{n}");
    assert!(s == "12-a");
}
