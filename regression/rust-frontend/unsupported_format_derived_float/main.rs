#![allow(dead_code)]

#[derive(Debug)]
struct P(f64);
fn main() {
    assert!(format!("{:?}", P(1.5)) == "P(1.5)");
}
