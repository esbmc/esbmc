fn sum(n: u8) -> u16 {
    if n == 0 {
        0
    } else {
        n as u16 + sum(n - 1)
    }
}

fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n <= 5);
    assert!(sum(n) != 15);
}
