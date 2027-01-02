#![allow(dead_code)]

#[derive(Debug)]
struct N {
    a: (),
    b: bool,
    c: (),
    d: (),
    e: (),
    f: (),
}
fn main() {
    let s = format!("{:?}", N { a: (), b: true, c: (), d: (), e: (), f: () });
    assert!(s == "N { a: (), b: true, c: (), d: (), e: (), f: () }");
}
