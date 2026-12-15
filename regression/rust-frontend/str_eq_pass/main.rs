fn eq(a: &str, b: &str) -> bool {
    a == b
}

fn code(s: &str) -> u8 {
    match s {
        "ab" => 1,
        "abc" => 2,
        _ => 0,
    }
}

fn main() {
    assert!(eq("ab", "ab"));
    assert!(!eq("ab", "ac"));
    assert!(!eq("a", "ab"));
    assert!(eq("", ""));
    assert!("h\u{e9}" != "he");
    assert!(code("ab") == 1 && code("abc") == 2 && code("a") == 0);
}
