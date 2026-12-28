#![allow(dead_code)]

#[derive(Debug)]
struct P(i32);
fn main() {
    let s = format!("{:?}", P(1));
    assert!(s == "P(2)");
}
