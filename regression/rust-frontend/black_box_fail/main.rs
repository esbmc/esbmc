// The result is the argument: a == 7 reaches the assertion unchanged.
use std::hint::black_box;

fn main() {
    let a = esbmc::any_u8();
    let b = black_box(a);
    assert!(b != 7);
}
