fn main() {
    let c = char::from(esbmc::any_u8());
    let len = format!("{c:?}").len();
    // Of these characters, only U+007F to U+00A0 and U+00AD become `\u{ad}`.
    if c > '~' {
        assert!(len == 4 || c <= '\u{a0}' || c == '\u{ad}');
    } else if c >= ' ' && c != '\\' && c != '\'' {
        assert!(len == 3);
    }
}
