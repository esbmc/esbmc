// U+0301 extends the character before it and U+200B is not printable. U+00E9, U+2192
// and U+1F600 are.
fn main() {
    assert!(format!("{:?}", "é→😀e\u{301}\u{200b}!") == "\"é→😀e\\u{301}\\u{200b}!\"");
    assert!(format!("{:?}{:?}", '\u{10ffff}', '\u{e000}') == "'\\u{10ffff}''\\u{e000}'");
}
