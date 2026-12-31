fn main() {
    let s = "a\u{e9}\u{20ac}!";
    let mut c = s.chars();
    assert!(c.nth(2) == Some('\u{e9}'));
}
