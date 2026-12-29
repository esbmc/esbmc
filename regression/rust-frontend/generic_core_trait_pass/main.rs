use std::ops::Add;

fn plus<T: Add<Output = T>>(a: T, b: T) -> T {
    a + b
}

fn main() {
    assert!(plus(1u8, 2) == 3);
}
