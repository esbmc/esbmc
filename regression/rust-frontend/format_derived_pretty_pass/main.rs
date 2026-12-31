#![allow(dead_code)]

#[derive(Debug)]
struct Inner(u8);
#[derive(Debug)]
struct Outer {
    x: Inner,
    y: bool,
}
fn main() {
    let s = format!("{:#?}", Outer { x: Inner(1), y: true });
    assert!(s == "Outer {\n    x: Inner(\n        1,\n    ),\n    y: true,\n}");
}
