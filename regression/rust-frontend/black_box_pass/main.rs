// black_box returns its argument for scalars, aggregates and arrays.
use std::hint::black_box;

#[derive(Clone, Copy)]
struct P {
    x: u8,
    y: i32,
}

fn main() {
    let a = esbmc::any_u8();
    let b = black_box(a);
    assert!(a == b);
    let p = black_box(P { x: a, y: -5 });
    assert!(p.x == a && p.y == -5);
    let arr = black_box([a, 1, 2]);
    assert!(arr[0] == a && arr[1] == 1 && arr[2] == 2);
}
