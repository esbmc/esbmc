#![allow(dead_code)]

#[derive(Debug)]
enum E {
    A,
    B(()),
    C { x: () },
}
fn main() {
    assert!(format!("{:?}{:?}", E::A, E::B(())) == "AB(())");
    let s = format!("{:?}", E::C { x: () });
    assert!(s == "C { x: () }");
}
