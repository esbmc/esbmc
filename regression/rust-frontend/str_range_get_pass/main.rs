fn main() {
    let s = "abc";
    let i = esbmc::any_usize();
    assert!(s.get(i..).is_some() == (i <= 3));
    assert!(s.get(3..) == Some(""));
    assert!(s.get(4..).is_none());
    let t = "a\u{e9}z";
    assert!(t.get(2..).is_none());
    assert!(t.get(1..3) == Some("\u{e9}"));
    assert!(t.get(..2).is_none());
}
