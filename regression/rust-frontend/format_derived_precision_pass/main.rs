#![allow(dead_code)]
use std::fmt;

struct Tag;
impl fmt::Debug for Tag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad("x\nyz")
    }
}
#[derive(Debug)]
struct Pair {
    tag: Tag,
    unit: (),
    text: &'static str,
}
fn main() {
    let pair = Pair {
        tag: Tag,
        unit: (),
        text: "ab",
    };
    // The fields inherit it; the names and `Debug` of text are not truncated.
    assert!(format!("{pair:.1?}").as_str() == "Pair { tag: x, unit: (, text: \"ab\" }");
    assert!(format!("{:#.3?}", Some(Tag)).as_str() == "Some(\n    x\n    y,\n)");
}
