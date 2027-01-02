// core escapes the control characters and `"`, not `'`.
fn main() {
    let text = "a\n\t\r\0\\\"'\x1b\x7f";
    assert!(format!("<{text:?}>") == "<\"a\\n\\t\\r\\0\\\\\\\"\\'\\u{1b}\\u{7f}\">");
    assert!(format!("{:?}{:?}", String::from("\x1f"), "") == "\"\\u{1f}\"\"\"");
}
