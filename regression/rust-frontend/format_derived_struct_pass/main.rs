#![allow(dead_code)]

#[derive(Debug)]
struct Two {
    a: u8,
    b: bool,
}
#[derive(Debug)]
struct Empty {}
#[derive(Debug)]
struct Outer {
    x: Two,
    y: Empty,
}
fn main() {
    let s = format!("{:?}", Outer { x: Two { a: 7, b: true }, y: Empty {} });
    assert!(s == "Outer { x: Two { a: 7, b: true }, y: Empty }");
}
