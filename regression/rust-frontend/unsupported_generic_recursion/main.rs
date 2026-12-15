fn nest<T: Copy>(n: u8, x: T) -> u8 {
    if n == 0 {
        0
    } else {
        nest(n - 1, (x, x)) + 1
    }
}

fn main() {
    assert!(nest(2, 1u8) == 2);
}
