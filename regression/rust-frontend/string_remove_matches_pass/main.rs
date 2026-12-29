#![feature(string_remove_matches)]
fn main() {
    let mut s = String::from("a\u{e9}\u{20ac}");
    s.remove_matches('\u{e9}');
    assert!(s.len() == 4 && s.as_bytes()[0] == b'a' && s.as_bytes()[1] == 0xe2 && s.as_bytes()[3] == 0xac);
}
