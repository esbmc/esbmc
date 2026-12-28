#![allow(dead_code)]

#[derive(Debug)]
struct S {
    xs: Vec<u8>,
    ys: [bool; 1],
}
fn main() {
    let s = format!(
        "{:?}",
        S {
            xs: vec![1, 2],
            ys: [true]
        }
    );
    assert!(s == "S { xs: [1, 2], ys: [true] }");
}
