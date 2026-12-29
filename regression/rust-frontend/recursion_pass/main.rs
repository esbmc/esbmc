fn sum(n: u8) -> u16 {
    if n == 0 {
        0
    } else {
        n as u16 + sum(n - 1)
    }
}

fn main() {
    assert!(sum(10) == 55);
}
