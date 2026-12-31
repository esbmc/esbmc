fn main() {
    let mut v = Vec::new();
    assert!(format!("{v:?}") == "[]");
    v.push((1u8, false));
    v.push((2, true));
    let s = format!("{v:?}");
    assert!(s == "[(1, false), (2, true)]");
}
