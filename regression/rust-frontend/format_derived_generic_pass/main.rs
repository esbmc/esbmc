#![allow(dead_code)]

#[derive(Debug)]
struct Pair<A, B> {
    a: A,
    b: B,
}
fn main() {
    let n = 5u8;
    let s = format!("{:?}", Pair { a: &n, b: Pair { a: Some(true), b: () } });
    assert!(s == "Pair { a: 5, b: Pair { a: Some(true), b: () } }");
}
