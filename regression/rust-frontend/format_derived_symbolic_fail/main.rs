#![allow(dead_code)]

#[derive(Debug)]
struct D(bool);
fn main() {
    let b = esbmc::any_bool();
    let s = format!("{:?}", D(b));
    assert!(s.len() == 7);
}
