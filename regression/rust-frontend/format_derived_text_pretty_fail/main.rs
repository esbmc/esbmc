#![allow(dead_code)]

// The newline in the text is escaped, so nothing after it is indented.
#[derive(Debug)]
struct Line(&'static str, char);
fn main() {
    let text = format!("{:#?}", Line("a\nb", 'c'));
    assert!(text == "Line(\n    \"a\\n    b\",\n    'c',\n)");
}
