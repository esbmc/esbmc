fn main() {
    let s = format!("{1},{0}", 1, 2);
    assert!(s.as_str() == "1,2");
}
