#![feature(string_remove_matches)]
fn main() {
    let mut s = String::from("a\u{e9}\u{20ac}");
    s.remove_matches('\u{e9}');
    assert!(s.as_bytes()[1] == 0xc3);
}
