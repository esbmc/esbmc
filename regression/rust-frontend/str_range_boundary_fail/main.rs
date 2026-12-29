fn main() {
    let t = "a\u{e9}z";
    let s = &t[2..];
    assert!(s.len() == 2);
}
