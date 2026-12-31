use std::fmt;

fn from_str(_: &'static str) -> fmt::Arguments<'static> {
    format_args!("other")
}
fn main() {
    let s = fmt::format(from_str("a"));
    assert!(s == "a");
}
