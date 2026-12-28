#![allow(dead_code)]

#[derive(Debug)]
enum E {
    A,
    B(()),
}
fn main() {
    let a = esbmc::any_bool();
    let s = format!("{:?}", if a { E::A } else { E::B(()) });
    assert!(s.len() == 1);
}
