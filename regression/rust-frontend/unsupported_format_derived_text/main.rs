#![allow(dead_code)]

#[derive(Debug)]
struct P(&'static str);
fn main() {
    assert!(format!("{:?}", P("a")) == "P(\"a\")");
}
