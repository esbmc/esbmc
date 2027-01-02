use std::fmt::Display;

fn main() {
    let inner: &dyn Display = &1u8;
    let outer: &dyn Display = &inner;
    assert!(outer.to_string() == "1");
}
