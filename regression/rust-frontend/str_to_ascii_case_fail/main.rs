fn main() {
    let upper = if esbmc::any_bool() {
        "ab".to_ascii_uppercase()
    } else {
        "a\u{e9}".to_ascii_uppercase()
    };
    assert!(upper.as_bytes()[1] == b'B');
}
