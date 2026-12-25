fn main() {
    let mut s = String::from("abcd");
    s.replace_range(1..3, "x");
    assert!(s == "axd");
}
