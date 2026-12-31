fn count(n: u8) -> u8 {
    if n == 0 {
        0
    } else {
        1 + count(n - 1)
    }
}

fn main() {
    let n = esbmc::any_u8();
    assert!(count(n) != 9);
}
