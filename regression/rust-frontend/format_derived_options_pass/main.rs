#![allow(dead_code)]

#[derive(Debug)]
struct P {
    x: i8,
    y: bool,
}
fn main() {
    let s = format!("{:+05?}", P { x: 7, y: true });
    assert!(s == "P { x: +0007, y: true  }");
}
