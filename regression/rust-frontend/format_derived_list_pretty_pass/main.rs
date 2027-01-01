#![allow(dead_code)]

#[derive(Debug)]
struct S {
    xs: Vec<u8>,
}
fn main() {
    let s = format!("{:#?}", S { xs: vec![1, 2] });
    assert!(s == "S {\n    xs: [\n        1,\n        2,\n    ],\n}");
}
