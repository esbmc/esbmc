fn main() {
    let t = "a\u{e9}z";
    assert!(t.get(2..).is_some());
}
