#[derive(PartialEq)]
struct P {
    x: u8,
}

fn main() {
    let p = P { x: 1 };
    let q = P { x: 2 };
    assert!(p != q);
}
