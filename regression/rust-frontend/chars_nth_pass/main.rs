fn main() {
    let s = "a\u{e9}\u{20ac}!";
    let mut c = s.chars();
    assert!(c.nth(1) == Some('\u{e9}'));
    assert!(c.nth(0) == Some('\u{20ac}'));
    assert!(c.nth(1) == None);
    let mut d = s.chars();
    assert!(d.nth(3) == Some('!'));
    let mut e = s.chars();
    assert!(e.nth(4) == None);
}
